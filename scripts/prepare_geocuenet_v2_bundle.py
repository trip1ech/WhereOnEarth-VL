"""Prepare ultra-lean Colab L4 bundle for GeoCueNet v2 (10,000 Images x Pruned Top-14 Physical Cues):
  - Samples 10,000 strictly creator-disjoint, globally balanced images from OSV-5M shards 00..74
    (~203 countries, ~2,970 unique photographers, zero ID or creator overlap with
     `author_holdout_66` or `official_test_300`).
  - Internal split: 9,000 train / 1,000 creator-disjoint Val14 (0 creator overlap).
  - Packages `author_holdout_66` (66 scenes + 127 isolated MCQ) AND locked `official_test_300`
    (300 unseen scenes across 147 countries) for one-shot L4 14-cue harvesting, frozen uncropped
    Dual (`DINOv2-base` + `StreetCLIP`) extraction, and 3-seed `B3_DUAL_proj` training & inference!
"""
import argparse
import hashlib
import io
import json
import random
import shutil
import subprocess
from collections import Counter, defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path("/Volumes/PortableSSD/Codex/GeoGuessr-Recognition")
SC25K_DIR = ROOT / "results/streetclip_25k"
AH_ZIP = ROOT / "data/author_holdout/author-holdout-eval.zip"
AH_EVAL = ROOT / "data/author_holdout/eval.jsonl"
T300_ZIP = ROOT / "data/official_test_300/official-test-300.zip"
T300_EVAL = ROOT / "data/official_test_300/test.jsonl"
T300_FOVEA_IN = ROOT / "results/vlm_test300_fovea_showdown/test300_fovea_input.zip"
MS_DIR = ROOT / "results/vlm_multiscale_cot"
DIR2_DIR = ROOT / "results/vlm_local_cue_dir2"
TAXONOMY = ROOT / "scripts/geoguessr_cue_taxonomy_v2_14.json"
OUT_DIR = ROOT / "results/geocuenet_v2_10k"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-images", type=int, default=10000)
    parser.add_argument("--max-shards", type=int, default=75)
    parser.add_argument("--max-per-country", type=int, default=150)
    parser.add_argument("--max-per-creator", type=int, default=20)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--timeout", type=int, default=7200)
    parser.add_argument("--seed", type=int, default=20261130)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Strictly exclude ALL IDs and ALL creators from author_holdout_66 and official_test_300
    ah_rows = [json.loads(l) for l in AH_EVAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    t300_rows = [json.loads(l) for l in T300_EVAL.read_text(encoding="utf-8").splitlines() if l.strip()]
    excl_ids = {r["id"] for r in ah_rows} | {r["id"] for r in t300_rows}
    excl_creators = {
        str(r.get("creator_id") or r.get("attribution") or "").strip().lower()
        for r in ah_rows + t300_rows
    } - {""}

    with ZipFile(SC25K_DIR / "phase_b_input.zip") as z0:
        m_bytes = z0.read("manifests_39k.zip")
        cc_names = json.loads(z0.read("country_names.json"))

    pool_raw = []
    seen_ids = set()
    with ZipFile(io.BytesIO(m_bytes)) as zm:
        for fn in ("gallery_images.jsonl", "train_images.jsonl", "validation_images.jsonl"):
            for line in zm.read(fn).decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                rid = r["id"]
                if rid in seen_ids or rid in excl_ids:
                    continue
                attr = str(r.get("attribution") or "").strip().lower()
                if attr and attr in excl_creators:
                    continue
                slot = int(r["archive_member"].split("/")[0])
                if slot >= args.max_shards:
                    continue
                seen_ids.add(rid)
                r["slot"] = slot
                pool_raw.append(r)

    # Country-balanced & creator-diverse round-robin sampling
    by_cc = defaultdict(list)
    for r in pool_raw:
        by_cc[r["country"]].append(r)
    for cc in by_cc:
        rng.shuffle(by_cc[cc])

    selected = []
    creator_cnt = Counter()
    cc_cnt = Counter()
    cc_order = sorted(by_cc.keys())
    rng.shuffle(cc_order)

    made_progress = True
    while len(selected) < args.n_images and made_progress:
        made_progress = False
        for cc in cc_order:
            if len(selected) >= args.n_images:
                break
            if cc_cnt[cc] >= args.max_per_country:
                continue
            bucket = by_cc[cc]
            while bucket:
                cand = bucket.pop()
                cid = cand["id"]
                attr = str(cand.get("attribution") or ("anon_" + cid)).strip().lower()
                if creator_cnt[attr] >= args.max_per_creator:
                    continue
                selected.append(cand)
                creator_cnt[attr] += 1
                cc_cnt[cc] += 1
                made_progress = True
                break

    # Strict creator-disjoint internal 90/10 train/val split
    by_creator = defaultdict(list)
    for r in selected:
        cid = r["id"]
        attr = str(r.get("attribution") or ("anon_" + cid)).strip().lower()
        by_creator[attr].append(r)
    creators = list(by_creator.keys())
    rng.shuffle(creators)
    target_val = int(round(len(selected) * args.val_frac))
    val_ids = set()
    for c in creators:
        if len(val_ids) >= target_val:
            break
        for r in by_creator[c]:
            val_ids.add(r["id"])

    for r in selected:
        r["split"] = "val" if r["id"] in val_ids else "train"

    n_tr = sum(r["split"] == "train" for r in selected)
    n_va = sum(r["split"] == "val" for r in selected)
    tr_creators = {str(r.get("attribution") or r["id"]).lower() for r in selected if r["split"] == "train"}
    va_creators = {str(r.get("attribution") or r["id"]).lower() for r in selected if r["split"] == "val"}
    assert not (tr_creators & va_creators), "Internal train/val creator leakage!"
    assert not ({r["id"] for r in selected} & excl_ids), "External ID leakage!"
    assert not ((tr_creators | va_creators) & excl_creators), "External creator leakage!"

    used_shards = sorted({r["slot"] for r in selected})
    t300_ccs = {r["country"] for r in t300_rows}
    cov = len(t300_ccs & set(cc_cnt.keys()))
    print(
        f"Selected {len(selected)} GeoCueNet v2 images across {len(cc_cnt)} countries "
        f"(test300 coverage={cov}/{len(t300_ccs)}), {len(by_creator)} unique creators, "
        f"{len(used_shards)} shards ({used_shards[0]:02d}..{used_shards[-1]:02d}) | "
        f"split: train={n_tr}, val={n_va} (0 external/internal creator overlap)",
        flush=True,
    )

    with ZipFile(DIR2_DIR / "dir2_phase1_results.zip") as z:
        base_mcq_bytes = z.read("base_8b_ah66_isolated_mcq.jsonl")
    with ZipFile(T300_FOVEA_IN) as zt:
        t300_ms_bytes = zt.read("official_test_300_multiscale.jsonl")

    transfer = OUT_DIR / "transfer"
    if transfer.exists():
        shutil.rmtree(transfer)
    transfer.mkdir(parents=True)

    bundle = OUT_DIR / "geocuenet_v2_10k_input.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("v2_manifest_10k.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
        z.write(TAXONOMY, "geoguessr_cue_taxonomy_v2_14.json")
        z.writestr("country_names.json", json.dumps(cc_names, ensure_ascii=False) + "\n")
        z.write(AH_ZIP, "author-holdout-eval.zip", compress_type=ZIP_STORED)
        z.write(T300_ZIP, "official-test-300.zip", compress_type=ZIP_STORED)
        z.write(MS_DIR / "author_holdout_multiscale.jsonl", "author_holdout_multiscale.jsonl")
        z.writestr("official_test_300_multiscale.jsonl", t300_ms_bytes)
        z.writestr("base_8b_ah66_isolated_mcq.jsonl", base_mcq_bytes)
        for src in (
            ROOT / "requirements-colab.txt",
            ROOT / "scripts/run_geocuenet_pilot.py",
            ROOT / "scripts/run_geocuenet_v2.py",
        ):
            z.write(src, src.name)

    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    print(f"Built {bundle} ({bundle.stat().st_size / 1e6:.2f} MB), sha256={sha}", flush=True)

    subprocess.run(["split", "-b", "10m", "-a", "2", str(bundle), str(transfer / "part-")], check=True)
    parts = sorted(transfer.glob("part-*"))
    print(f"Split into {len(parts)} part(s) in {transfer}", flush=True)

    drive_py = f"""import hashlib, os, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
root = Path("/content/geocue_v2")
root.mkdir(exist_ok=True)
parts = sorted(Path("/content").glob("gcn2-part-*"))
bundle = root / "geocuenet_v2_10k_input.zip"
if not bundle.exists():
    with bundle.open("wb") as dst:
        for p in parts:
            with p.open("rb") as src:
                shutil.copyfileobj(src, dst)
actual = hashlib.sha256(bundle.read_bytes()).hexdigest()
if actual != "{sha}":
    raise RuntimeError(f"SHA mismatch: {{actual}} != {sha}")
print("GeoCueNet v2 10k bundle verified:", actual, flush=True)
if not (root / "run_geocuenet_v2.py").exists():
    with ZipFile(bundle) as z:
        z.extractall(root)

def run(cmd):
    with subprocess.Popen(cmd, cwd=root, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)

print("Installing pinned deps...", flush=True)
run([sys.executable, "-m", "pip", "install", "--quiet", "-r", "requirements-colab.txt"])
res = root / "results"
res.mkdir(exist_ok=True)
run([sys.executable, "-u", "run_geocuenet_v2.py", str(root), str(res)])

out_zip = root / "geocuenet_v2_10k_results.zip"
with ZipFile(out_zip, "w", compression=ZIP_DEFLATED) as z:
    for fp in sorted(res.rglob("*")):
        if fp.is_file() and not fp.is_relative_to(res / "tmp") and not fp.is_relative_to(res / "ckpt_shards"):
            z.write(fp, str(fp.relative_to(res)))
print(f"Exported {{out_zip}} ({{out_zip.stat().st_size / 1e6:.2f}} MB)", flush=True)
"""
    (transfer / "drive_colab.py").write_text(drive_py, encoding="utf-8")

    run_sh = f"""#!/bin/bash
set -euo pipefail
cli="/Users/ching-chichou/.local/bin/colab"
name="woe-geocue-v2"
target="{OUT_DIR}"
cleanup() {{
    "$cli" stop --session "$name" || "$cli" sessions
}}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

assigned=0
for gpu_try in 1 2 3 4 5; do
    echo "=== GPU assign attempt $gpu_try ({args.gpu} only) ==="
    if "$cli" new --session "$name" --gpu {args.gpu} < /dev/null; then
        assigned=1
        break
    fi
    echo "{args.gpu} busy, waiting 25s..."
    sleep 25
done
if [ "$assigned" -eq 0 ]; then
    echo "Could not acquire {args.gpu}."
    exit 1
fi
for part in "$target"/transfer/part-*; do
    "$cli" upload --session "$name" "$part" "/content/gcn2-${{part##*/}}"
done
for attempt in 1 2 3; do
    echo "=== exec attempt $attempt ==="
    if "$cli" exec --session "$name" --timeout {args.timeout} --file "$target/transfer/drive_colab.py" < /dev/null; then
        break
    fi
    if [ "$attempt" -eq 3 ]; then
        echo "All 3 exec attempts failed."
        exit 1
    fi
    echo "WebSocket hiccup, retrying in 10s..."
    sleep 10
done
"$cli" download --session "$name" /content/geocue_v2/geocuenet_v2_10k_results.zip "$target/geocuenet_v2_10k_results.zip"
"""
    sh = transfer / "run.sh"
    sh.write_text(run_sh, encoding="utf-8")
    sh.chmod(0o755)
    print(f"Ready: {sh}", flush=True)


if __name__ == "__main__":
    main()
