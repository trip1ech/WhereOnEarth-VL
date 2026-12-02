"""Prepare ultra-lean Colab L4 bundle for the 3x3 Backbone Ablation:
  {StreetCLIP-Only, DINOv2-Only, Dual (DINOv2+StreetCLIP)}
    x {Frozen kNN, GeoCueProjector, End-to-End Top-Blocks Pixel Fine-Tuning}

Reuses the EXACT 13,984 pilot bounding boxes + 381 author_holdout_66 boxes + 127 isolated MCQ
boxes already harvested by GroundingDINO-Tiny (zero GroundingDINO runtime -> ~13 min total on L4!).
"""
import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

ROOT = Path("/Volumes/PortableSSD/Codex/GeoGuessr-Recognition")
PILOT_DIR = ROOT / "results/geocuenet_pilot"
OUT_DIR = ROOT / "results/geocuenet_ablation"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--timeout", type=int, default=4500)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    transfer = OUT_DIR / "transfer"
    if transfer.exists():
        shutil.rmtree(transfer)
    transfer.mkdir(parents=True)

    bundle = OUT_DIR / "geocuenet_ablation_input.zip"
    with (
        ZipFile(PILOT_DIR / "geocuenet_pilot_input.zip") as z_in,
        ZipFile(PILOT_DIR / "geocuenet_pilot_results.zip") as z_res,
        ZipFile(bundle, "w", compression=ZIP_DEFLATED) as z,
    ):
        for fn in (
            "pilot_manifest.jsonl",
            "geoguessr_cue_taxonomy.json",
            "country_names.json",
            "author_holdout_multiscale.jsonl",
            "base_8b_ah66_isolated_mcq.jsonl",
        ):
            z.writestr(fn, z_in.read(fn))
        z.writestr("author-holdout-eval.zip", z_in.read("author-holdout-eval.zip"), compress_type=ZIP_STORED)
        # Reuse exact pre-detected GroundingDINO boxes (saves 36 min of L4!)
        z.writestr("pilot_crops_meta.jsonl", z_res.read("pilot_crops_meta.jsonl"))
        z.writestr("ah20_crops_meta.jsonl", z_res.read("ah20_crops_meta.jsonl"))
        for src in (
            ROOT / "requirements-colab.txt",
            ROOT / "scripts/run_geocuenet_pilot.py",
            ROOT / "scripts/run_geocuenet_ablation.py",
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
root = Path("/content/geocue_abl")
root.mkdir(exist_ok=True)
parts = sorted(Path("/content").glob("gcna-part-*"))
bundle = root / "geocuenet_ablation_input.zip"
if not bundle.exists():
    with bundle.open("wb") as dst:
        for p in parts:
            with p.open("rb") as src:
                shutil.copyfileobj(src, dst)
actual = hashlib.sha256(bundle.read_bytes()).hexdigest()
if actual != "{sha}":
    raise RuntimeError(f"SHA mismatch: {{actual}} != {sha}")
print("GeoCueNet ablation bundle verified:", actual, flush=True)
if not (root / "run_geocuenet_ablation.py").exists():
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
run([sys.executable, "-u", "run_geocuenet_ablation.py", str(root), str(res)])

out_zip = root / "geocuenet_ablation_results.zip"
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
name="woe-geocue-abl"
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
    "$cli" upload --session "$name" "$part" "/content/gcna-${{part##*/}}"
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
"$cli" download --session "$name" /content/geocue_abl/geocuenet_ablation_results.zip "$target/geocuenet_ablation_results.zip"
"""
    sh = transfer / "run.sh"
    sh.write_text(run_sh, encoding="utf-8")
    sh.chmod(0o755)
    print(f"Ready: {sh}", flush=True)


if __name__ == "__main__":
    main()
