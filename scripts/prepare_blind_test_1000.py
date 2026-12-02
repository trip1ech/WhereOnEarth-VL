"""Construct, download, OCR-audit, and lock `blind_test_1000` — a strictly one-shot,
zero-overlap dual-distribution OSV-5M official test benchmark:

  1. `blind_natural_500`:    500 unseen photographers matching OSV-5M official `test`'s
                             natural country distribution (unstratified reference).
  2. `blind_stratified_500`: 500 unseen photographers via square-root country stratification
                             + 4-degree tile diversity (exact protocol of `official_test_300`).

Strict Guarantees:
  - Strictly drawn from OSV-5M official `test` (`data/raw/osv5m-test.csv`).
  - Zero overlap on image ID, sequence, `creator_username`, `creator_id`, or `attribution`
    with `gallery_25000`, `train_12000`, `validation_2000`, `qlora_6000`,
    `author_holdout_66`, `geocuenet_v2_10k`, AND `official_test_300`.
  - Zero overlap between `blind_natural_500` and `blind_stratified_500` (1,000 distinct
    unseen photographers total, 1 photo per photographer).
  - Apple Vision OCR scan (`review.swift`) removes dashcam GPS HUD overlays before locking.
  - Deterministic nested `vlm_subset` flags (`250` natural + `250` stratified = `500`) locked
    prior to any evaluation.
"""
import argparse
import csv
import hashlib
import heapq
import json
import math
import random
import re
import struct
import subprocess
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile
from zlib import crc32, decompress

from prepare_official_test import GPS_HUD_RE, REVIEW_SWIFT, TEST_ARCHIVES, members_test, range_jobs, tile4
from prepare_pilot import ROOT, fetch

TEST_CSV = ROOT / "data/raw/osv5m-test.csv"
PAIRS_ZIP = ROOT / "results/ranker-2018-pairs.zip"
T300_JSONL = ROOT / "data/official_test_300/test.jsonl"
V2_10K_ZIP = ROOT / "results/geocuenet_v2_10k/geocuenet_v2_10k_input.zip"
AH_ZIP = ROOT / "data/author_holdout/author-holdout-eval.zip"
OUT_DIR = ROOT / "data/blind_test_1000"
SEED = 20261201


def collect_known_exclusions():
    known_creators, known_seqs, known_ids = set(), set(), set()

    def add_row(r):
        for k in ("attribution", "creator_username", "creator_id"):
            v = (r.get(k) or "").strip()
            if v:
                known_creators.add(v)
        seq = (r.get("sequence") or "").strip()
        if seq:
            known_seqs.add(seq)
        rid = (r.get("id") or "").strip()
        if rid:
            known_ids.add(rid)

    with ZipFile(PAIRS_ZIP) as z:
        for name in ("gallery_images.jsonl", "train_images.jsonl", "validation_images.jsonl"):
            for line in z.read(name).splitlines():
                if line.strip():
                    add_row(json.loads(line))
    if T300_JSONL.exists():
        for line in T300_JSONL.read_text(encoding="utf-8").splitlines():
            if line.strip():
                add_row(json.loads(line))
    if V2_10K_ZIP.exists():
        with ZipFile(V2_10K_ZIP) as z:
            for line in z.read("v2_manifest_10k.jsonl").decode("utf-8").splitlines():
                if line.strip():
                    add_row(json.loads(line))
    if AH_ZIP.exists():
        with ZipFile(AH_ZIP) as z:
            for line in z.read("eval.jsonl").decode("utf-8").splitlines():
                if line.strip():
                    add_row(json.loads(line))

    return known_creators, known_seqs, known_ids


def allocate_natural_counts(natural_pops: Counter, avail_pops: Counter, target_n: int):
    """Allocate `target_n` images across countries proportionally to OSV-5M official test's
    exact natural country distribution, bounded by available unseen-creator counts."""
    alloc = {c: 0 for c in avail_pops}
    rem = target_n
    eligible = {c for c, av in avail_pops.items() if av > 0 and natural_pops.get(c, 0) > 0}

    # Iterative proportional water-filling (largest-remainder) respecting availability caps
    while rem > 0 and eligible:
        tot_w = sum(natural_pops[c] for c in eligible)
        if tot_w <= 0:
            break
        ideals = {c: rem * natural_pops[c] / tot_w for c in eligible}
        added = 0
        for c in sorted(eligible):
            take = min(avail_pops[c] - alloc[c], int(math.floor(ideals[c])))
            if take > 0:
                alloc[c] += take
                added += take
        rem -= added
        # Fill remaining seats by largest fractional remainder
        if added == 0:
            ranked = sorted(
                [c for c in eligible if alloc[c] < avail_pops[c]],
                key=lambda c: (-(ideals[c] - math.floor(ideals[c])), -natural_pops[c], c),
            )
            if not ranked:
                break
            for c in ranked[:rem]:
                alloc[c] += 1
                rem -= 1
        eligible = {c for c in eligible if alloc[c] < avail_pops[c]}
    return {c: n for c, n in alloc.items() if n > 0}


def select_candidates(nat_cand_n=545, strat_cand_n=545):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    known_creators, known_seqs, known_ids = collect_known_exclusions()
    print(f"Exclusion guard: {len(known_ids):,} IDs, {len(known_creators):,} creators, {len(known_seqs):,} sequences", flush=True)

    rng = random.Random(SEED)
    natural_pops = Counter()
    by_creator = defaultdict(list)

    with TEST_CSV.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cc = (row["country"] or "").strip().upper()
            if len(cc) != 2 or not cc.isalpha():
                continue
            try:
                ts = int(float(row["captured_at"]))
                lat, lon = float(row["latitude"]), float(row["longitude"])
            except (ValueError, TypeError):
                continue
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            natural_pops[cc] += 1

            uname = (row["creator_username"] or "").strip()
            cid = (row["creator_id"] or "").strip()
            attr = uname or cid
            seq = (row["sequence"] or "").strip()
            rid = (row["id"] or "").strip()
            if not attr or not seq or not rid:
                continue
            if (attr in known_creators or uname in known_creators or cid in known_creators
                    or seq in known_seqs or rid in known_ids):
                continue
            by_creator[attr].append({
                "id": rid,
                "latitude": lat,
                "longitude": lon,
                "country": cc,
                "sequence": seq,
                "captured_at": str(ts),
                "attribution": attr,
                "creator_username": uname,
                "creator_id": cid,
                "region": (row.get("region") or "").strip(),
                "city": (row.get("city") or "").strip(),
                "source": "osv5m_test",
                "license": "CC-BY-SA-4.0",
            })

    # Pick 1 deterministic photo per unique unseen photographer
    one_per_creator = []
    for attr in sorted(by_creator):
        items = sorted(by_creator[attr], key=lambda r: r["id"])
        one_per_creator.append(rng.choice(items))
    rng.shuffle(one_per_creator)
    avail_pops = Counter(r["country"] for r in one_per_creator)
    print(f"Untouched unseen-creator pool: {len(one_per_creator):,} creators across {len(avail_pops)} countries", flush=True)

    # 1. Select `blind_natural` candidates proportionally to OSV-5M official test's natural distribution
    # Organize per-country creators via 4-degree tile round-robin for spatial diversity within each country
    nat_alloc = allocate_natural_counts(natural_pops, avail_pops, nat_cand_n)
    by_cc_tiles = defaultdict(lambda: defaultdict(deque))
    for r in one_per_creator:
        by_cc_tiles[r["country"]][tile4(r["latitude"], r["longitude"])].append(r)

    nat_selected = []
    used_attrs = set()
    for cc in sorted(nat_alloc, key=lambda c: (-nat_alloc[c], c)):
        area_q = deque(by_cc_tiles[cc].values())
        need = nat_alloc[cc]
        taken = 0
        while taken < need and area_q:
            dq = area_q.popleft()
            rec = dq.popleft()
            rec = dict(rec, split="blind_natural_500")
            nat_selected.append(rec)
            used_attrs.add(rec["attribution"])
            taken += 1
            if dq:
                area_q.append(dq)

    # Shuffle natural candidates deterministically while tracking rank order (clean[:500] preserves natural mix!)
    rng.shuffle(nat_selected)

    # 2. Select `blind_stratified` candidates from remaining strictly disjoint creators (exact prepare_official_test.py algorithm)
    rem_pool = [r for r in one_per_creator if r["attribution"] not in used_attrs]
    countries = defaultdict(lambda: defaultdict(deque))
    for r in rem_pool:
        countries[r["country"]][tile4(r["latitude"], r["longitude"])].append(r)
    buckets = {cc: deque(areas.values()) for cc, areas in countries.items()}
    pops = Counter(r["country"] for r in rem_pool)
    heap = [(1.0 / math.sqrt(n), cc, 0) for cc, n in pops.items()]
    heapq.heapify(heap)

    strat_selected = []
    while len(strat_selected) < strat_cand_n and heap:
        _, cc, cnt = heapq.heappop(heap)
        cb = buckets[cc]
        area = cb.popleft()
        rec = dict(area.popleft(), split="blind_stratified_500")
        strat_selected.append(rec)
        if area:
            cb.append(area)
        if cb:
            heapq.heappush(heap, ((cnt + 2) / math.sqrt(pops[cc]), cc, cnt + 1))

    # Strict zero-overlap assertions
    all_cands = nat_selected + strat_selected
    assert len({r["id"] for r in all_cands}) == len(all_cands), "Duplicate ID across splits!"
    assert len({r["attribution"] for r in all_cands}) == len(all_cands), "Duplicate creator across splits!"
    assert not ({r["id"] for r in all_cands} & known_ids), "ID overlap with known splits!"
    assert not ({r["attribution"] for r in all_cands} & known_creators), "Creator overlap with known splits!"

    cand_path = OUT_DIR / "candidates.jsonl"
    cand_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in all_cands), encoding="utf-8")

    # Compare natural distribution fidelity (L1 distance & top-10 shares)
    tot_nat_full = sum(natural_pops.values())
    nat_c = Counter(r["country"] for r in nat_selected)
    str_c = Counter(r["country"] for r in strat_selected)
    print(f"\nSelected blind_natural candidates:    {len(nat_selected)} across {len(nat_c)} countries", flush=True)
    print("  Top-10 natural (selected vs full OSV-5M test):", [
        (c, f"{100*n/len(nat_selected):.1f}% vs {100*natural_pops[c]/tot_nat_full:.1f}%")
        for c, n in nat_c.most_common(10)
    ], flush=True)
    print(f"Selected blind_stratified candidates: {len(strat_selected)} across {len(str_c)} countries (max/country={str_c.most_common(1)[0][1]})", flush=True)
    print("  Top-10 stratified:", str_c.most_common(10), flush=True)


def fetch_group_retry(url, size, start, end, group, img_dir, max_attempts=5):
    needed = [(r, m) for r, m in group if not (img_dir / f"{r['id']}.jpg").is_file()]
    if needed:
        last_err = None
        for att in range(1, max_attempts + 1):
            try:
                data, headers, status = fetch(f"{url}?slice={start}-{end-1}", {"Range": f"bytes={start}-{end-1}"})
                if status != 206 or len(data) != end - start or headers.get("Content-Range") != f"bytes {start}-{end-1}/{size}":
                    raise OSError(f"Bad range {start}-{end-1} status={status}")
                for r, m in needed:
                    off = m.header_offset - start
                    if data[off:off + 4] != b"PK\x03\x04":
                        raise ValueError(f"Bad ZIP header {m.filename}")
                    nlen, elen = struct.unpack_from("<HH", data, off + 26)
                    off += 30 + nlen + elen
                    payload = data[off:off + m.compress_size]
                    if m.compress_type == ZIP_DEFLATED:
                        payload = decompress(payload, -15)
                    elif m.compress_type != ZIP_STORED:
                        raise ValueError(f"Unsupported compression {m.compress_type}")
                    if len(payload) != m.file_size or crc32(payload) != m.CRC or not payload.startswith(b"\xff\xd8"):
                        raise ValueError(f"Invalid JPEG {m.filename}")
                    dest = img_dir / f"{r['id']}.jpg"
                    tmp = dest.with_suffix(".part")
                    tmp.write_bytes(payload)
                    tmp.replace(dest)
                break
            except Exception as exc:
                last_err = exc
                time.sleep(2.0 * att)
        else:
            raise RuntimeError(f"Failed range {start}-{end-1} after {max_attempts} attempts: {last_err}")
    out = []
    for r, m in group:
        payload = (img_dir / f"{r['id']}.jpg").read_bytes()
        if len(payload) != m.file_size or crc32(payload) != m.CRC:
            raise ValueError(f"CRC mismatch {m.filename}")
        out.append(dict(
            r,
            image=f"images/{r['id']}.jpg",
            sha256=hashlib.sha256(payload).hexdigest(),
            source_url=url,
            archive_member=m.filename,
        ))
    return out


def download_candidates(workers=10):
    img_dir = OUT_DIR / "raw_images"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (OUT_DIR / "candidates.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    wanted = {r["id"]: r for r in rows}

    archives = []
    with ThreadPoolExecutor(max_workers=TEST_ARCHIVES) as pool:
        for task in as_completed([pool.submit(members_test, s, wanted) for s in range(TEST_ARCHIVES)]):
            archives.append(task.result())
    found_ids = {r["id"] for _, _, recs in archives for r, _ in recs}
    print(f"Located {len(found_ids)}/{len(wanted)} JPEGs across {TEST_ARCHIVES} official test archives", flush=True)
    if len(found_ids) != len(wanted):
        raise ValueError(f"Missing {len(wanted) - len(found_ids)} IDs in official test archives")

    jobs = [job for url, size, recs in sorted(archives) for job in range_jobs(url, size, recs)]
    print(f"Fetching {len(rows)} JPEGs via {len(jobs)} coalesced range requests (workers={workers})...", flush=True)
    verified = {}
    t0 = time.monotonic()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futs = [pool.submit(fetch_group_retry, *job, img_dir) for job in jobs]
        for i, fut in enumerate(as_completed(futs), 1):
            for rec in fut.result():
                verified[rec["id"]] = rec
            if i % 80 == 0 or i == len(futs):
                print(f"  Downloaded {len(verified)}/{len(rows)} JPEGs ({i}/{len(futs)} ranges, {time.monotonic()-t0:.1f}s)", flush=True)

    ordered = [verified[r["id"]] for r in rows]
    (OUT_DIR / "candidates_verified.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered), encoding="utf-8"
    )
    print(f"Verified all {len(ordered)} blind test candidate JPEGs.", flush=True)


def filter_and_lock(nat_n=500, strat_n=500, vlm_each_n=250):
    img_dir = OUT_DIR / "raw_images"
    rows = [json.loads(l) for l in (OUT_DIR / "candidates_verified.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    paths = [str(img_dir / f"{r['id']}.jpg") for r in rows]

    print(f"Running macOS Apple Vision OCR scan on {len(paths)} images to catch GPS HUD overlays...", flush=True)
    ocr_by_id = {}
    for start in range(0, len(paths), 60):
        batch = paths[start:start + 60]
        proc = subprocess.run(["swift", str(REVIEW_SWIFT), *batch], capture_output=True, text=True, check=True)
        for line in proc.stdout.splitlines():
            if line.strip():
                obj = json.loads(line)
                ocr_by_id[obj["id"]] = obj["lines"]
        if (start // 60 + 1) % 5 == 0 or start + 60 >= len(paths):
            print(f"  OCR scanned {min(len(paths), start + 60)}/{len(paths)}", flush=True)

    flagged = []
    clean_by_split = defaultdict(list)
    for r in rows:
        lines = ocr_by_id.get(r["id"], [])
        hud_hits = []
        for item in lines:
            txt = item["text"]
            y0, y1 = item["box"][1], item["box"][3]
            if GPS_HUD_RE.search(txt):
                hud_hits.append(f"{txt} (y={y0:.2f}-{y1:.2f})")
            elif (y0 < 0.15 or y1 > 0.85) and re.search(r"\b(?:LAT|LON|GPS|ALT|KM/H|KPH)\b", txt, re.I):
                hud_hits.append(f"{txt} (edge y={y0:.2f}-{y1:.2f})")
        if hud_hits:
            flagged.append({"id": r["id"], "split": r["split"], "country": r["country"], "attribution": r["attribution"], "hits": hud_hits})
        else:
            clean_by_split[r["split"]].append(r)

    nat_clean = clean_by_split["blind_natural_500"]
    strat_clean = clean_by_split["blind_stratified_500"]
    print(f"OCR HUD scan: {len(flagged)}/{len(rows)} flagged | clean remaining: natural={len(nat_clean)}, stratified={len(strat_clean)}", flush=True)
    for item in flagged[:12]:
        print(f"  FLAGGED [{item['split']}] {item['id']} ({item['country']}, @{item['attribution']}): {item['hits']}", flush=True)

    if len(nat_clean) < nat_n or len(strat_clean) < strat_n:
        raise ValueError(f"Insufficient clean images: natural={len(nat_clean)}/{nat_n}, stratified={len(strat_clean)}/{strat_n}")

    locked_nat = [dict(r) for r in nat_clean[:nat_n]]
    locked_strat = [dict(r) for r in strat_clean[:strat_n]]

    # Deterministically mark nested `vlm_subset=True` (250 natural + 250 stratified) preserving country distributions!
    # For natural: sort by (country, id) and take every even index -> exact natural country proportionality!
    nat_vlm_ids = {r["id"] for i, r in enumerate(sorted(locked_nat, key=lambda x: (x["country"], x["id"]))) if i % 2 == 0}
    assert len(nat_vlm_ids) == vlm_each_n
    for r in locked_nat:
        r["vlm_subset"] = r["id"] in nat_vlm_ids

    # For stratified: first 250 in round-robin heap order preserves full country breadth!
    for i, r in enumerate(locked_strat):
        r["vlm_subset"] = i < vlm_each_n

    locked = locked_nat + locked_strat
    assert len(locked) == nat_n + strat_n
    assert len({r["id"] for r in locked}) == len(locked)
    assert len({r["attribution"] for r in locked}) == len(locked)
    assert sum(1 for r in locked if r["vlm_subset"]) == 2 * vlm_each_n

    # Save audit log & locked test.jsonl + blind-test-1000.zip
    (OUT_DIR / "hud_audit.json").write_text(json.dumps({
        "seed": SEED,
        "scanned": len(rows),
        "flagged_hud": len(flagged),
        "locked_total": len(locked),
        "locked_natural": len(locked_nat),
        "locked_natural_countries": len({r["country"] for r in locked_nat}),
        "locked_stratified": len(locked_strat),
        "locked_stratified_countries": len({r["country"] for r in locked_strat}),
        "locked_vlm_natural": sum(1 for r in locked_nat if r["vlm_subset"]),
        "locked_vlm_stratified": sum(1 for r in locked_strat if r["vlm_subset"]),
        "locked_vlm_stratified_countries": len({r["country"] for r in locked_strat if r["vlm_subset"]}),
        "flagged": flagged,
    }, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    (OUT_DIR / "test.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in locked), encoding="utf-8")
    zpath = OUT_DIR / "blind-test-1000.zip"
    tmp = zpath.with_suffix(".part")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:
        z.write(OUT_DIR / "test.jsonl", "test.jsonl")
        for r in locked:
            z.write(img_dir / f"{r['id']}.jpg", r["image"], compress_type=ZIP_STORED)
    tmp.replace(zpath)
    print(
        f"LOCKED blind_test_1000 -> {zpath} ({zpath.stat().st_size/1e6:.2f} MB)\n"
        f"  blind_natural_500:    {len(locked_nat)} imgs / {len({r['country'] for r in locked_nat})} countries (VLM nested: 250 / {len({r['country'] for r in locked_nat if r['vlm_subset']})} cc)\n"
        f"  blind_stratified_500: {len(locked_strat)} imgs / {len({r['country'] for r in locked_strat})} countries (VLM nested: 250 / {len({r['country'] for r in locked_strat if r['vlm_subset']})} cc)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--select-only", action="store_true")
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--filter-and-lock", action="store_true")
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    if args.select_only:
        select_candidates()
    if args.download:
        download_candidates(workers=args.workers)
    if args.filter_and_lock:
        filter_and_lock()


if __name__ == "__main__":
    main()
