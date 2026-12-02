"""Prepare compact Colab A100 bundle + fast parallel-upload launcher for Stage 20
Strictly One-Shot Dual-Distribution Blind Evaluation (`blind_test_1000`).
"""
import hashlib
import io
import json
import shutil
import struct
import subprocess
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
BLIND_ZIP = ROOT / "data/blind_test_1000/blind-test-1000.zip"
SC25K_DIR = ROOT / "results/streetclip_25k"
FOVEA_IN_ZIP = ROOT / "results/vlm_test300_fovea_showdown/test300_fovea_input.zip"
V2_RES_ZIP = ROOT / "results/geocuenet_v2_10k/geocuenet_v2_10k_results.zip"
OUT_DIR = ROOT / "results/blind_test_1000"


def convert_safetensors_f32_to_bf16(raw_bytes: bytes) -> bytes:
    """Losslessly convert F32 LoRA safetensors to BF16 (matching A100 compute dtype) for 2x smaller upload."""
    hlen = struct.unpack("<Q", raw_bytes[:8])[0]
    hdr = json.loads(raw_bytes[8:8 + hlen].decode("utf-8"))
    body = memoryview(raw_bytes)[8 + hlen:]

    new_hdr = {}
    if "__metadata__" in hdr:
        new_hdr["__metadata__"] = hdr["__metadata__"]
    chunks = []
    offset = 0
    for k, meta in hdr.items():
        if k == "__metadata__":
            continue
        s0, s1 = meta["data_offsets"]
        seg = body[s0:s1]
        if meta["dtype"] == "F32":
            u32 = np.frombuffer(seg, dtype=np.uint32).copy()
            # IEEE round-to-nearest-even from FP32 -> BF16
            bf16 = ((u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)
            out_b = bf16.tobytes()
            new_dtype = "BF16"
        else:
            out_b = bytes(seg)
            new_dtype = meta["dtype"]
        chunks.append(out_b)
        new_hdr[k] = {"dtype": new_dtype, "shape": meta["shape"], "data_offsets": [offset, offset + len(out_b)]}
        offset += len(out_b)

    hdr_bytes = json.dumps(new_hdr, separators=(",", ":")).encode("utf-8")
    # Pad header to 8-byte alignment with trailing spaces (safetensors convention)
    pad = (-len(hdr_bytes)) % 8
    hdr_bytes += b" " * pad
    return struct.pack("<Q", len(hdr_bytes)) + hdr_bytes + b"".join(chunks)


def shrink_geocuenet_pt_fp16(raw_bytes: bytes) -> bytes:
    ckpt = torch.load(io.BytesIO(raw_bytes), map_location="cpu")
    ckpt["states"] = [
        {k: (v.half() if torch.is_floating_point(v) else v) for k, v in st.items()}
        for st in ckpt["states"]
    ]
    buf = io.BytesIO()
    torch.save(ckpt, buf)
    return buf.getvalue()


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    transfer = OUT_DIR / "transfer"
    if transfer.exists():
        shutil.rmtree(transfer)
    transfer.mkdir(parents=True)

    assert BLIND_ZIP.exists(), f"Missing {BLIND_ZIP} — run prepare_blind_test_1000.py first!"

    # Compact gallery-only NPZ (~30 MB instead of 55 MB full 39k NPZ)
    sc_full = np.load(SC25K_DIR / "streetclip_39k_plus_test300.npz")
    gal_npz = OUT_DIR / "_tmp_gallery_only.npz"
    np.savez_compressed(
        gal_npz,
        gallery_features=sc_full["gallery_features"],
        country_codes=sc_full["country_codes"],
        text_feats_ens=sc_full["text_feats_ens"],
    )

    bundle = OUT_DIR / "blind_test_1000_input.zip"
    req_scripts = [
        "phase1.py",
        "encode_and_train_streetclip_25k.py",
        "kde_vlm_utils.py",
        "multiscale_vlm_utils.py",
        "run_step0_grounding_attention.py",
        "run_dir2_harvest_crops.py",
        "train_hier_fovea_lora.py",
        "run_locked_test300_fovea_showdown.py",
        "run_geocuenet_pilot.py",
        "run_geocuenet_v2.py",
        "run_blind_test_1000.py",
    ]

    with ZipFile(bundle, "w", compression=ZIP_DEFLATED, compresslevel=6) as zout:
        zout.write(BLIND_ZIP, "blind-test-1000.zip", compress_type=ZIP_STORED)
        zout.write(gal_npz, "streetclip_gallery_only.npz", compress_type=ZIP_STORED)
        with ZipFile(SC25K_DIR / "manifests_39k.zip") as zm:
            zout.writestr("gallery_images.jsonl", zm.read("gallery_images.jsonl"))
        with ZipFile(SC25K_DIR / "streetclip_25k_results.zip") as zr:
            zout.writestr("streetclip_25k_ranker.pt", zr.read("streetclip_25k_ranker.pt"))
        with ZipFile(V2_RES_ZIP) as zv2:
            g_shrunk = shrink_geocuenet_pt_fp16(zv2.read("geocuenet_v2_proj_ens3.pt"))
            zout.writestr("geocuenet_v2_proj_ens3.pt", g_shrunk)
        with ZipFile(FOVEA_IN_ZIP) as zf:
            zout.writestr("country_names.json", zf.read("country_names.json"))
            for info in zf.infolist():
                if info.filename.startswith("hier_ep1_adapter/") and not info.is_dir():
                    data = zf.read(info.filename)
                    if info.filename.endswith(".safetensors"):
                        data = convert_safetensors_f32_to_bf16(data)
                    zout.writestr(info.filename, data)
        zout.write(ROOT / "scripts/geoguessr_cue_taxonomy_v2_14.json", "geoguessr_cue_taxonomy_v2_14.json")
        zout.write(ROOT / "requirements-colab.txt", "requirements-colab.txt")
        for s in req_scripts:
            zout.write(ROOT / "scripts" / s, s)

    gal_npz.unlink()
    sha = hashlib.sha256(bundle.read_bytes()).hexdigest()
    (OUT_DIR / "blind_test_1000_input.sha256").write_text(f"{sha}  {bundle.name}\n", encoding="utf-8")
    subprocess.run(["split", "-b", "10m", str(bundle), str(transfer / "part-")], check=True)
    parts = sorted(transfer.glob("part-*"))
    print(f"Built compact {bundle.name}: {bundle.stat().st_size/1e6:.2f} MB ({len(parts)} chunks, sha={sha[:12]}...)", flush=True)

    drive_py = f"""import hashlib, os, shutil, subprocess, sys
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path("/content/blind1k")
root.mkdir(exist_ok=True)
parts = sorted(Path("/content").glob("b1k-part-*"))
bundle = root / "blind_test_1000_input.zip"
if not bundle.exists():
    with bundle.open("wb") as dst:
        for p in parts:
            with p.open("rb") as src:
                shutil.copyfileobj(src, dst)
actual = hashlib.sha256(bundle.read_bytes()).hexdigest()
if actual != "{sha}":
    raise RuntimeError(f"SHA mismatch: {{actual}} != {sha}")
print("blind_test_1000 bundle verified:", actual, flush=True)
if not (root / "run_blind_test_1000.py").exists():
    with ZipFile(bundle) as z:
        z.extractall(root)

def run(cmd):
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root) + (":" + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with subprocess.Popen(cmd, cwd=root, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors="replace", bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
        if proc.wait():
            raise subprocess.CalledProcessError(proc.returncode, cmd)

print("Installing pinned deps...", flush=True)
run([sys.executable, "-m", "pip", "install", "--quiet", "-r", "requirements-colab.txt", "timm"])
res = root / "results"
res.mkdir(exist_ok=True)
run([sys.executable, "-u", "run_blind_test_1000.py", "--input-dir", str(root), "--output-dir", str(res)])

out_zip = root / "blind_test_1000_results.zip"
keep_files = [
    "osv5m_baseline_1000.jsonl",
    "system1_retrieval_1000.json",
    "blind_1000_multiscale.jsonl",
    "blind_1000_sc_feats.npz",
    "blind_1000_geocuenet_meta.jsonl",
    "blind_1000_geocuenet_aux.npz",
    "vlm_zeroshot_500.jsonl",
    "hybrid_grounding_500.jsonl",
    "hier_fovea_500.jsonl",
]
with ZipFile(out_zip, "w", compression=ZIP_DEFLATED) as z:
    for fn in keep_files:
        fp = res / fn
        if fp.exists():
            z.write(fp, fn)
print(f"Exported {{out_zip}} ({{out_zip.stat().st_size / 1e6:.2f}} MB)", flush=True)
"""
    (transfer / "drive_colab.py").write_text(drive_py, encoding="utf-8")
    (transfer / "ping.py").write_text("print('Kernel warm / upload keepalive', flush=True)\n", encoding="utf-8")

    run_sh = OUT_DIR / "run.sh"
    run_sh.write_text(f"""#!/bin/bash
set -euo pipefail
cli="${{COLAB_CLI:-colab}}"
name="woe-blind-1000"
target="{OUT_DIR}"
cleanup() {{
    "$cli" stop --session "$name" || "$cli" sessions
}}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# Default Colab L4 (auto-adapts batch sizes inside run_blind_test_1000.py)
assigned=0
for gpu_try in 1 2 3 4 5 6; do
    echo "=== GPU assign attempt $gpu_try (L4) ==="
    if "$cli" new --session "$name" --gpu L4 < /dev/null; then
        assigned=1
        break
    fi
    echo "L4 busy, waiting 25s..."
    sleep 25
done
if [ "$assigned" -eq 0 ]; then
    echo "Could not acquire L4."
    exit 1
fi

# Warm kernel immediately to prevent idle eviction during upload
"$cli" exec --session "$name" --timeout 120 --file "$target/transfer/ping.py" < /dev/null

# Upload 3 chunks concurrently with per-chunk retry
upload_one() {{
    local part="$1"
    local bn="${{part##*/}}"
    for u_try in 1 2 3; do
        if "$cli" upload --session "$name" "$part" "/content/b1k-$bn" < /dev/null; then
            return 0
        fi
        echo "Retry upload $bn ($u_try/3)..."
        sleep 5
    done
    return 1
}}

pids=()
idx=0
for part in "$target"/transfer/part-*; do
    upload_one "$part" &
    pids+=($!)
    idx=$((idx + 1))
    if [ $((idx % 3)) -eq 0 ]; then
        for pid in "${{pids[@]}}"; do wait "$pid"; done
        pids=()
    fi
    if [ $((idx % 9)) -eq 0 ]; then
        "$cli" exec --session "$name" --timeout 120 --file "$target/transfer/ping.py" < /dev/null || true
    fi
done
if [ "${{#pids[@]}}" -gt 0 ]; then
    for pid in "${{pids[@]}}"; do wait "$pid"; done
fi
echo "All $idx chunks uploaded!"

for attempt in 1 2 3; do
    echo "=== exec attempt $attempt ==="
    if "$cli" exec --session "$name" --timeout 10800 --file "$target/transfer/drive_colab.py" < /dev/null; then
        break
    fi
    if [ "$attempt" -eq 3 ]; then
        echo "All 3 exec attempts failed."
        exit 1
    fi
    echo "WebSocket hiccup, retrying in 10s..."
    sleep 10
done

"$cli" download --session "$name" /content/blind1k/blind_test_1000_results.zip "$target/blind_test_1000_results.zip" < /dev/null
echo "Downloaded $target/blind_test_1000_results.zip"
""", encoding="utf-8")
    run_sh.chmod(0o755)
    print(f"Wrote driver & launcher: {run_sh}", flush=True)


if __name__ == "__main__":
    main()
