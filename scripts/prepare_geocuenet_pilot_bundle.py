"""Prepare ultra-lean Colab L4 bundle for Plan A Small-Scale Pilot:
Object-Level Geo-Contrastive Learning (`GeoCueNet`) across 20 GeoGuessr Physical Cue Categories.

Selects 3,000 strictly creator-disjoint, country-balanced street-view images from the first
30 OSV-5M train shards (00..29, spanning ~186 countries), partitioned 2,700 train / 300 internal
creator-disjoint val, with zero ID or photographer overlap with `author_holdout_66` or `official_test_300`.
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
T300_EVAL = ROOT / "data/official_test_300/test.jsonl"
MS_DIR = ROOT / "results/vlm_multiscale_cot"
DIR2_DIR = ROOT / "results/vlm_local_cue_dir2"
TAXONOMY = ROOT / "scripts/geoguessr_cue_taxonomy.json"
OUT_DIR = ROOT / "results/geocuenet_pilot"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-images", type=int, default=3000)
    parser.add_argument("--max-shards", type=int, default=30)
    parser.add_argument("--max-per-country", type=int, default=30)
    parser.add_argument("--max-per-creator", type=int, default=3)
    parser.add_argument("--val-frac", type=float, default=0.10)
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--timeout", type=int, default=5400)
    parser.add_argument("--seed", type=int, default=20261126)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    # Strictly exclude ALL IDs and creators from author_holdout_66 and official_test_300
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
        for fn in ("gallery_images.jsonl", "train_images.jsonl"):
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
                attr = str(cand.get("attribution") or f"anon_{cand['id']}").strip().lower()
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
        attr = str(r.get("attribution") or f"anon_{r['id']}").strip().lower()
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
    used_shards = sorted({r["slot"] for r in selected})
    print(
        f"Selected {len(selected)} pilot images across {len(cc_cnt)} countries, "
        f"{len(by_creator)} unique creators, {len(used_shards)} shards ({used_shards[0]:02d}..{used_shards[-1]:02d}) | "
        f"internal split: train={n_tr}, val={n_va} (0 creator overlap)",
        flush=True,
    )

    with ZipFile(DIR2_DIR / "dir2_phase1_results.zip") as z:
        base_mcq_bytes = z.read("base_8b_ah66_isolated_mcq.jsonl")

    transfer = OUT_DIR / "transfer"
    if transfer.exists():
        shutil.rmtree(transfer)
    transfer.mkdir(parents=True)

    bundle = OUT_DIR / "geocuenet_pilot_input.zip"
    with ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z:
        z.writestr("pilot_manifest.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in selected))
        z.write(TAXONOMY, "geoguessr_cue_taxonomy.json")
        z.writestr("country_names.json", json.dumps(cc_names, ensure_ascii=False) + "\n")
        z.write(AH_ZIP, "author-holdout-eval.zip", compress_type=ZIP_STORED)
        z.write(MS_DIR / "author_holdout_multiscale.jsonl", "author_holdout_multiscale.jsonl")
        z.writestr("base_8b_ah66_isolated_mcq.jsonl", base_mcq_bytes)
        for src in (
            ROOT / "requirements-colab.txt",
            ROOT / "scripts/run_geocuenet_pilot.py",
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
root = Path("/content/geocue_pilot")
root.mkdir(exist_ok=True)
parts = sorted(Path("/content").glob("gcn-part-*"))
bundle = root / "geocuenet_pilot_input.zip"
if not bundle.exists():
    with bundle.open("wb") as dst:
        for p in parts:
            with p.open("rb") as src:
                shutil.copyfileobj(src, dst)
actual = hashlib.sha256(bundle.read_bytes()).hexdigest()
if actual != "{sha}":
    raise RuntimeError(f"SHA mismatch: {{actual}} != {sha}")
print("GeoCueNet pilot bundle verified:", actual, flush=True)
if not (root / "run_geocuenet_pilot.py").exists():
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
run([sys.executable, "-u", "run_geocuenet_pilot.py", str(root), str(res)])

out_zip = root / "geocuenet_pilot_results.zip"
with ZipFile(out_zip, "w", compression=ZIP_DEFLATED) as z:
    for fp in sorted(res.rglob("*")):
        if fp.is_file() and not fp.is_relative_to(res / "tmp"):
            z.write(fp, str(fp.relative_to(res)))
print(f"Exported {{out_zip}} ({{out_zip.stat().st_size / 1e6:.2f}} MB)", flush=True)
"""
    (transfer / "drive_colab.py").write_text(drive_py, encoding="utf-8")

    run_sh = f"""#!/bin/bash
set -euo pipefail
cli="/Users/ching-chichou/.local/bin/colab"
name="woe-geocue-pilot"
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
    "$cli" upload --session "$name" "$part" "/content/gcn-${{part##*/}}"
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
"$cli" download --session "$name" /content/geocue_pilot/geocuenet_pilot_results.zip "$target/geocuenet_pilot_results.zip"
"""
    sh = transfer / "run.sh"
    sh.write_text(run_sh, encoding="utf-8")
    sh.chmod(0o755)
    print(f"Ready: {sh}", flush=True)


if __name__ == "__main__":
    main()
