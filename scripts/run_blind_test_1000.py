"""Stage 20 Worker (Colab A100): Strictly One-Shot Dual-Distribution Blind Evaluation
on `blind_test_1000` (500 natural OSV-5M test + 500 square-root stratified unseen creators).

Zero training, zero tuning on blind data. Runs four clean sequential GPU stages with
incremental resume checkpointing:
  Stage A (All 1,000 imgs): External reference `osv5m/baseline` (batched).
  Stage B (All 1,000 imgs): System 1 `geolocal/StreetCLIP` 25k Gallery + locked Stage 1
                            `GeoProjector` + Spatial KDE + Text-Probe + Stage 2
                            `ListwiseGeoRanker` + Top-8 Multi-Scale KDE clusters.
  Stage C (All 1,000 imgs): System 3 `GeoCueNet v2` (`GroundingDINO-Tiny` Top-14 +
                            frozen uncropped `DINOv2-base` & `StreetCLIP` + locked
                            3-seed `geocuenet_v2_proj_ens3.pt` Aux country probabilities).
  Stage D (Nested 500 imgs: 250 natural + 250 stratified):
                            System 2 `Qwen/Qwen3-VL-8B-Instruct` (4-bit NF4, bf16):
                              - Pass 0: Unbiased Standalone Zero-Shot (`+zs_hi` 2-stage gate)
                              - Pass 1: Hybrid Native Visual Fovea Grounding (6-class + zero-sky open fallback)
                              - Pass 2: Locked `Hier-Fovea Ep1` LM LoRA Direct JSON + exact cluster logits
"""
import argparse
import gc
import hashlib
import inspect
import io
import json
import math
import os
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageOps
from peft import PeftModel
from transformers import (
    AutoModel,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
)

from encode_and_train_streetclip_25k import (
    GeoProjector,
    ListwiseGeoRanker,
    STREETCLIP,
    build_candidate_features,
    compute_gallery_local_density,
    encode_pil_list,
    haversine_vec_np,
    retrieve_diff_creator,
)
from kde_vlm_utils import ZERO_SHOT_PROMPT, parse_vlm_json
from multiscale_vlm_utils import (
    build_multiscale_clusters,
    compute_kde_log_scores,
    geoscore,
    haversine_km,
    parse_multiscale_json,
)
from phase1 import OSV_CODE, OSV_REV, clean_image, coordinates, haversine
from run_dir2_harvest_crops import build_open_harvest_prompt, parse_and_filter_local_boxes
from run_geocuenet_v2 import (
    DINO_ID,
    GDINO_ID,
    GeoCueProjectorV2,
    detect_14_cues_batch,
    extract_uncropped_dual_gpu,
)
from run_locked_test300_fovea_showdown import (
    CAMERA_META_PAT,
    append_jsonl,
    load_done_map,
    run_pass2_eval,
)
from run_step0_grounding_attention import (
    CUE_PRIORITY,
    GROUNDING_PROMPT,
    generate_batch_single_img,
    load_clean_image,
    load_model as load_qwen8b,
    parse_grounding_boxes,
)
from train_hier_fovea_lora import get_cluster_digit_ids

MODEL_ID = "Qwen/Qwen3-VL-8B-Instruct"


def load_pil_768(path: Path) -> Image.Image:
    with Image.open(path) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    rgb.thumbnail((768, 768), Image.Resampling.LANCZOS)
    return Image.frombytes("RGB", rgb.size, rgb.tobytes())


def stage_a_osv5m(rows, img_dir: Path, runtime_dir: Path, out_dir: Path):
    out_path = out_dir / "osv5m_baseline_1000.jsonl"
    done = load_done_map(out_path)
    if len(done) == len(rows):
        print(f"[Stage A] Resumed complete osv5m/baseline ({len(done)}/{len(rows)})", flush=True)
        return [done[r["id"]] for r in rows]

    print(f"\n=== Stage A: Running osv5m/baseline on {len(rows)} blind images ===", flush=True)
    t0 = time.monotonic()
    repo = runtime_dir / "osv5m-official"
    if not (repo / ".git").is_dir():
        subprocess.run(["git", "init", "-q", str(repo)], check=True)
    if not (repo / "models/huggingface.py").is_file():
        subprocess.run(
            ["git", "-C", str(repo), "fetch", "--depth", "1", "https://github.com/gastruc/osv5m.git", OSV_CODE],
            check=True,
        )
        subprocess.run(["git", "-C", str(repo), "checkout", "--detach", "FETCH_HEAD"], check=True)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from models.huggingface import Geolocalizer

    cwd = Path.cwd()
    try:
        os.chdir(repo)
        model = Geolocalizer.from_pretrained("osv5m/baseline", revision=OSV_REV).to("cuda").eval()
    finally:
        os.chdir(cwd)

    todo = [r for r in rows if r["id"] not in done]
    bs = 64
    with torch.inference_mode():
        for s in range(0, len(todo), bs):
            batch = todo[s:s + bs]
            xs = torch.stack([model.transform(clean_image(img_dir / f"{r['id']}.jpg")) for r in batch]).to("cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                out_rad = model(xs).float().cpu().numpy()
            recs = []
            for r, (lat_r, lon_r) in zip(batch, out_rad):
                lat, lon = coordinates(math.degrees(float(lat_r)), math.degrees(float(lon_r)))
                dist = haversine(r["latitude"], r["longitude"], lat, lon)
                rec = {
                    "id": r["id"],
                    "split": r["split"],
                    "vlm_subset": bool(r["vlm_subset"]),
                    "country": r["country"],
                    "latitude": float(r["latitude"]),
                    "longitude": float(r["longitude"]),
                    "guess_latitude": lat,
                    "guess_longitude": lon,
                    "distance_km": dist,
                }
                recs.append(rec)
                done[r["id"]] = rec
            append_jsonl(out_path, recs)
            if (s // bs + 1) % 4 == 0 or s + bs >= len(todo):
                print(f"  osv5m/baseline: {len(done)}/{len(rows)} ({time.monotonic()-t0:.1f}s)", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()
    ordered = [done[r["id"]] for r in rows]
    for sp in ("blind_natural_500", "blind_stratified_500"):
        sub = [x["distance_km"] for x in ordered if x["split"] == sp]
        gs_m = float(np.mean([geoscore(d) for d in sub]))
        print(f"  [Stage A] osv5m/baseline {sp}: GS={gs_m:.1f}, med={np.median(sub):.1f}km, <=25km={100*np.mean([d<=25 for d in sub]):.1f}%", flush=True)
    return ordered


def stage_b_system1(rows, img_dir: Path, in_dir: Path, out_dir: Path, cc_names: dict):
    ms_path = out_dir / "blind_1000_multiscale.jsonl"
    res_path = out_dir / "system1_retrieval_1000.json"
    if ms_path.exists() and res_path.exists():
        ms_rows = [json.loads(l) for l in ms_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if len(ms_rows) == len(rows):
            print(f"[Stage B] Resumed complete System 1 ({len(ms_rows)}/{len(rows)})", flush=True)
            return ms_rows

    print(f"\n=== Stage B: System 1 StreetCLIP 25k + Stage 1 GeoProj + Stage 2 Listwise ({len(rows)} imgs) ===", flush=True)
    t0 = time.monotonic()
    device = torch.device("cuda")

    # 1. Encode all 1,000 blind images (exact full EXIF-oriented <=768px match to Stage 11 line 453!)
    pils_full = [load_pil_768(img_dir / f"{r['id']}.jpg") for r in rows]
    sc_proc = CLIPProcessor.from_pretrained(STREETCLIP)
    sc_model = CLIPModel.from_pretrained(STREETCLIP).to(device).eval()
    q_fp16 = encode_pil_list(sc_model, sc_proc, pils_full, batch_size=128)
    del sc_model, sc_proc, pils_full
    gc.collect()
    torch.cuda.empty_cache()

    qf = q_fp16.astype(np.float32)
    qf /= np.linalg.norm(qf, axis=-1, keepdims=True)
    np.savez_compressed(out_dir / "blind_1000_sc_feats.npz", ids=np.array([r["id"] for r in rows]), features_full=q_fp16)

    # 2. Load frozen 25k gallery & locked Stage 1 / Stage 2 checkpoints
    gal = [json.loads(l) for l in (in_dir / "gallery_images.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    g_npz = np.load(in_dir / "streetclip_gallery_only.npz")
    gf = g_npz["gallery_features"].astype(np.float32)
    gf /= np.linalg.norm(gf, axis=-1, keepdims=True)
    text_ens = g_npz["text_feats_ens"].astype(np.float32)

    ckpt = torch.load(in_dir / "streetclip_25k_ranker.pt", map_location="cpu", weights_only=False)
    cc_vocab = [str(c) for c in ckpt["country_vocab"]]
    cc_to_idx = {c: i for i, c in enumerate(cc_vocab)}
    num_cc = len(cc_vocab)

    g_lat = np.array([r["latitude"] for r in gal], dtype=np.float64)
    g_lon = np.array([r["longitude"] for r in gal], dtype=np.float64)
    g_cc = np.array([r["country"] for r in gal])
    g_cc_idx = np.array([cc_to_idx[c] for c in g_cc], dtype=np.int64)
    g_attr = np.array([r["attribution"] for r in gal])
    g_cc_counts = Counter(g_cc_idx.tolist())
    cc_freq_log = np.array([math.log(g_cc_counts.get(i, 1) / len(gal)) for i in range(num_cc)], dtype=np.float32)
    g_density = compute_gallery_local_density(g_lat, g_lon, sigma_km=200.0)

    q_lat = np.array([r["latitude"] for r in rows], dtype=np.float64)
    q_lon = np.array([r["longitude"] for r in rows], dtype=np.float64)
    q_cc = np.array([r["country"] for r in rows])
    q_attr = np.array([r["attribution"] for r in rows])

    # Text-probe log-probs (exact scale=30.0)
    txt_logits = (qf @ text_ens.T) * 30.0
    txt_logits -= txt_logits.max(axis=1, keepdims=True)
    q_txt_lp = (txt_logits - np.log(np.exp(txt_logits).sum(axis=1, keepdims=True))).astype(np.float32)

    # Project with locked Stage 1 GeoProjector
    proj = GeoProjector(dim=768, hidden=768, num_countries=num_cc).to(device)
    proj.load_state_dict(ckpt["projector"])
    proj.eval()
    gf_t = torch.as_tensor(gf, device=device)
    qf_t = torch.as_tensor(qf, device=device)
    with torch.inference_mode():
        g_proj = proj.encode(gf_t)
        q_proj = proj.encode(qf_t)
        q_aux_lp = F.log_softmax(proj.country_head(q_proj), dim=-1).cpu().numpy()

    raw_top, raw_sim = retrieve_diff_creator(qf_t, q_attr, gf_t, g_attr, k=100)
    proj_top, proj_sim = retrieve_diff_creator(q_proj, q_attr, g_proj, g_attr, k=100)

    # Raw cosines for Stage 2 24-feature builder
    raw_cos_proj = np.empty(proj_top.shape, dtype=np.float32)
    for s in range(0, len(qf), 250):
        e = min(len(qf), s + 250)
        raw_cos_proj[s:e] = np.einsum("nd,nkd->nk", qf[s:e], gf[proj_top[s:e]])

    q_feats, proj_kde_lin = build_candidate_features(
        proj_top, proj_sim, raw_cos_proj, q_aux_lp, q_txt_lp,
        g_lat, g_lon, g_cc_idx, g_density, cc_freq_log,
    )

    ranker = ListwiseGeoRanker(feat_dim=q_feats.shape[-1], hidden=64, dropout=0.2).to(device)
    ranker.load_state_dict(ckpt["ranker"])
    ranker.eval()
    with torch.inference_mode():
        rk_logits = ranker(
            torch.as_tensor(proj_sim, device=device),
            torch.as_tensor(q_feats, device=device),
        ).cpu().numpy()

    # Exact KDE log-scores for Raw+KDE+Text and Stage 1 GeoProj+KDE+Text (tau=0.03, sigma=500, wt=0.4)
    raw_kde_lp, _ = compute_kde_log_scores(raw_top, raw_sim, g_lat, g_lon, tau=0.03, sigma=500.0)
    proj_kde_lp, proj_pwd = compute_kde_log_scores(proj_top, proj_sim, g_lat, g_lon, tau=0.03, sigma=500.0)

    row_arange = np.arange(len(rows))
    raw_txt_scores = raw_kde_lp + 0.4 * q_txt_lp[row_arange[:, None], g_cc_idx[raw_top]]
    proj_txt_scores = proj_kde_lp + 0.4 * q_txt_lp[row_arange[:, None], g_cc_idx[proj_top]]

    # Collect per-image predictions for all System 1 variants
    picks = {
        "raw_streetclip_top1": raw_top[:, 0],
        "raw_streetclip_kde_text": raw_top[row_arange, raw_txt_scores.argmax(axis=1)],
        "stage1_geoproj_top1": proj_top[:, 0],
        "stage1_geoproj_kde": proj_top[row_arange, proj_kde_lp.argmax(axis=1)],
        "stage1_geoproj_kde_text": proj_top[row_arange, proj_txt_scores.argmax(axis=1)],
        "stage2_listwise_ranker": proj_top[row_arange, rk_logits.argmax(axis=1)],
    }

    sys1_preds = {}
    for mname, g_idx in picks.items():
        dists = haversine_vec_np(q_lat, q_lon, g_lat[g_idx], g_lon[g_idx])
        pccs = g_cc[g_idx]
        sys1_preds[mname] = [
            {
                "id": rows[i]["id"],
                "split": rows[i]["split"],
                "vlm_subset": bool(rows[i]["vlm_subset"]),
                "true_country": rows[i]["country"],
                "guess_country": str(pccs[i]),
                "guess_latitude": float(g_lat[g_idx[i]]),
                "guess_longitude": float(g_lon[g_idx[i]]),
                "distance_km": float(dists[i]),
            }
            for i in range(len(rows))
        ]
        for sp in ("blind_natural_500", "blind_stratified_500"):
            mask = np.array([r["split"] == sp for r in rows])
            gs_m = float(np.mean(5000.0 * np.exp(-dists[mask] / 1492.7)))
            cc_r = float(100.0 * np.mean(pccs[mask] == q_cc[mask]))
            print(f"  [Stage B] {mname:25s} {sp}: GS={gs_m:.1f}, cc={cc_r:.1f}%, med={np.median(dists[mask]):.1f}km", flush=True)

    # Build exact Multi-Scale Top-8 KDE Cluster Distributions for all 1,000 images!
    ms_rows = []
    for i, r in enumerate(rows):
        dist_info = build_multiscale_clusters(
            proj_top[i], proj_sim[i], proj_kde_lp[i], proj_pwd[i], q_txt_lp[i],
            g_lat, g_lon, g_cc, cc_vocab, cc_names,
        )
        ms_rows.append({
            "id": r["id"],
            "split": r["split"],
            "vlm_subset": bool(r["vlm_subset"]),
            "image": r["image"],
            "sha256": r["sha256"],
            "country": r["country"],
            "latitude": float(r["latitude"]),
            "longitude": float(r["longitude"]),
            "kde_distribution": dist_info,
        })

    ms_path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in ms_rows), encoding="utf-8")
    res_path.write_text(json.dumps(sys1_preds), encoding="utf-8")

    del proj, ranker, gf_t, qf_t, g_proj, q_proj
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage B] Done in {time.monotonic()-t0:.1f}s.", flush=True)
    return ms_rows


def stage_c_geocuenet(rows, img_dir: Path, in_dir: Path, out_dir: Path):
    meta_path = out_dir / "blind_1000_geocuenet_meta.jsonl"
    aux_path = out_dir / "blind_1000_geocuenet_aux.npz"
    if meta_path.exists() and aux_path.exists():
        print("[Stage C] Resumed complete GeoCueNet v2 outputs.", flush=True)
        return

    print(f"\n=== Stage C: System 3 GeoCueNet v2 (Top-14 GroundingDINO + Uncropped Dual + 3-Seed Aux) on {len(rows)} imgs ===", flush=True)
    t0 = time.monotonic()
    device = torch.device("cuda")
    tax = json.loads((in_dir / "geoguessr_cue_taxonomy_v2_14.json").read_text(encoding="utf-8"))
    ckpt = torch.load(in_dir / "geocuenet_v2_proj_ens3.pt", map_location="cpu", weights_only=False)
    cat_list = ckpt["taxonomy"]
    cat_to_id = {c: i for i, c in enumerate(cat_list)}
    cc_vocab = ckpt["cc_vocab"]

    # 1. Detect Top-14 physical cues with GroundingDINO-Tiny (exact Stage 19 setup!)
    gd_proc = AutoProcessor.from_pretrained(GDINO_ID)
    if hasattr(gd_proc, "image_processor") and hasattr(gd_proc.image_processor, "size"):
        gd_proc.image_processor.size = {"shortest_edge": 640, "longest_edge": 800}
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to(device).eval()
    pp_sig = inspect.signature(gd_proc.post_process_grounded_object_detection).parameters
    pp_kwarg_name = "threshold" if "threshold" in pp_sig else "box_threshold"

    is_large_gpu = torch.cuda.get_device_properties(0).total_memory > 35e9
    gd_bs = 16 if is_large_gpu else 8
    ext_bs = 256 if is_large_gpu else 128
    pils_768 = [load_pil_768(img_dir / f"{r['id']}.jpg") for r in rows]
    cleaned_all = []
    chunk_sz = 128
    for s in range(0, len(rows), chunk_sz):
        cl = detect_14_cues_batch(gd_model, gd_proc, pils_768[s:s + chunk_sz], tax["detector_groups"], pp_kwarg_name, batch_size=gd_bs)
        cleaned_all.extend(cl)
        print(f"  GroundingDINO Top-14: {min(len(rows), s + chunk_sz)}/{len(rows)} ({time.monotonic()-t0:.1f}s)", flush=True)

    del gd_model, gd_proc, pils_768
    gc.collect()
    torch.cuda.empty_cache()

    crop_pils, crop_meta = [], []
    for r, kept in zip(rows, cleaned_all):
        for c in kept:
            crop_pils.append(c["pil"])
            crop_meta.append({
                "id": r["id"],
                "split": r["split"],
                "country": r["country"],
                "cat_id": c["cat_id"],
                "score": c["score"],
                "bbox_1000": c["bbox_1000"],
                "area_frac": c["area_frac"],
                "sharpness": c["sharpness"],
            })
    cov = len({m["id"] for m in crop_meta})
    print(f"  Harvested {len(crop_meta)} clean crops covering {cov}/{len(rows)} ({100*cov/len(rows):.1f}%) blind images.", flush=True)

    # 2. Extract frozen uncropped DINOv2-base (224x224 -> 1536-d) + GPU-bicubic StreetCLIP (336x336 -> 768-d)
    dino_model = AutoModel.from_pretrained(DINO_ID).to(device).eval()
    sc_model = CLIPModel.from_pretrained(STREETCLIP).to(device).eval()
    sc_size = int(getattr(sc_model.config.vision_config, "image_size", 336))
    dino_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    dino_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    sc_mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], device=device).view(1, 3, 1, 1)
    sc_std = torch.tensor([0.26862954, 0.26130258, 0.27577711], device=device).view(1, 3, 1, 1)

    d_f16, s_f16 = extract_uncropped_dual_gpu(
        dino_model, dino_mean, dino_std, sc_model, sc_mean, sc_std, sc_size, crop_pils, batch_size=ext_bs
    )
    del dino_model, sc_model, crop_pils
    gc.collect()
    torch.cuda.empty_cache()

    # 3. Run all 3 locked B3_DUAL_ens3_10k projector seeds and average calibrated softmax probabilities
    dual_np = np.concatenate([d_f16.astype(np.float32), s_f16.astype(np.float32)], axis=1)
    cat_ids_np = np.array([cat_to_id[m["cat_id"]] for m in crop_meta], dtype=np.int64)
    aux_sum = np.zeros((len(crop_meta), len(cc_vocab)), dtype=np.float32)

    for si, state in enumerate(ckpt["states"]):
        pm = GeoCueProjectorV2(
            in_dim=ckpt["in_dim"],
            hidden_dim=ckpt["hidden_dim"],
            out_dim=ckpt["out_dim"],
            n_cats=len(cat_list),
            n_countries=len(cc_vocab),
        ).to(device)
        pm.load_state_dict(state)
        pm.eval()
        with torch.inference_mode():
            for st in range(0, len(crop_meta), 512):
                xb = torch.from_numpy(dual_np[st:st + 512]).to(device)
                cb = torch.from_numpy(cat_ids_np[st:st + 512]).to(device)
                _, logits, _ = pm(xb, cb)
                aux_sum[st:st + 512] += F.softmax(logits.float(), dim=-1).cpu().numpy()
        del pm
    aux_ens = (aux_sum / len(ckpt["states"])).astype(np.float16)

    meta_path.write_text("".join(json.dumps(m, ensure_ascii=False) + "\n" for m in crop_meta), encoding="utf-8")
    np.savez_compressed(aux_path, B3_DUAL_ens3_10k=aux_ens, cc_vocab=np.array(cc_vocab))

    t1 = sum(cc_vocab[int(np.argmax(aux_ens[i]))] == m["country"] for i, m in enumerate(crop_meta))
    print(f"[Stage C] Done in {time.monotonic()-t0:.1f}s | Blind single-crop 202-cc Top-1 = {100*t1/max(1,len(crop_meta)):.2f}%", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def stage_d_system2_vlm(ms_rows, img_dir: Path, in_dir: Path, out_dir: Path, cc_names: dict):
    vlm_rows = [r for r in ms_rows if r["vlm_subset"]]
    print(f"\n=== Stage D: System 2 Qwen3-VL-8B + Locked Hier-Fovea Ep1 on Nested {len(vlm_rows)} Blind Images ===", flush=True)
    t0 = time.monotonic()

    model, processor, _rev = load_qwen8b(MODEL_ID)
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    processor.tokenizer.padding_side = "left"
    digit_ids = get_cluster_digit_ids(processor.tokenizer)

    is_large_gpu = torch.cuda.get_device_properties(0).total_memory > 35e9
    bs0 = 16 if is_large_gpu else 8
    bs_g = 16 if is_large_gpu else 8
    bs2 = 8 if is_large_gpu else 4

    # Pass 0: Unbiased Standalone Zero-Shot (standalone 8B baseline + exact 2-stage `+zs_hi` gate)
    zs_path = out_dir / "vlm_zeroshot_500.jsonl"
    zs_done = load_done_map(zs_path)
    zs_todo = [r for r in vlm_rows if r["id"] not in zs_done]
    if zs_todo:
        print(f"\n--- Pass 0: Unbiased Standalone Zero-Shot ({len(zs_todo)} remaining, bs={bs0}) ---", flush=True)
        tp0 = time.monotonic()
        for s in range(0, len(zs_todo), bs0):
            batch = zs_todo[s:s + bs0]
            imgs = [load_clean_image(img_dir / f"{r['id']}.jpg", max_edge=896) for r in batch]
            prompts = [ZERO_SHOT_PROMPT] * len(batch)
            with torch.autocast("cuda", dtype=compute_dtype):
                raws = generate_batch_single_img(model, processor, imgs, prompts, max_new_tokens=160)
            recs = []
            for r, raw in zip(batch, raws):
                parsed = parse_vlm_json(raw, cc_names)
                coords = parsed["coordinates"]
                dist = haversine_km(r["latitude"], r["longitude"], coords[0], coords[1]) if coords else None
                rec = {
                    "id": r["id"],
                    "split": r["split"],
                    "true_country": r["country"],
                    "guess_country": parsed["country"],
                    "guess_coordinates": list(coords) if coords else None,
                    "confidence": parsed["confidence"],
                    "distance_km": round(dist, 2) if dist is not None else None,
                    "parsed": parsed["parsed"],
                    "raw": raw,
                }
                recs.append(rec)
                zs_done[r["id"]] = rec
            append_jsonl(zs_path, recs)
            if (s // bs0 + 1) % 5 == 0 or s + bs0 >= len(zs_todo):
                print(f"  Pass 0 Zero-Shot: {len(zs_done)}/{len(vlm_rows)} ({(time.monotonic()-tp0)/60:.1f}m)", flush=True)
    else:
        print(f"  [Resume] Pass 0 Zero-Shot complete ({len(zs_done)}/{len(vlm_rows)})", flush=True)
    torch.cuda.empty_cache()

    # Pass 1: Hybrid Native Visual Fovea Grounding (exact Stage 16: 6-class + zero-sky open fallback)
    g_path = out_dir / "hybrid_grounding_500.jsonl"
    g_done = load_done_map(g_path)
    g_todo = [r for r in vlm_rows if r["id"] not in g_done]
    if g_todo:
        print(f"\n--- Pass 1A: Step-0 6-Class Grounding on {len(g_todo)} blind images (bs={bs_g}) ---", flush=True)
        tp1 = time.monotonic()
        g6_raw_map = {}
        for i in range(0, len(g_todo), bs_g):
            batch_r = g_todo[i:i + bs_g]
            imgs = [load_clean_image(img_dir / f"{r['id']}.jpg", max_edge=768) for r in batch_r]
            prompts = [GROUNDING_PROMPT for _ in batch_r]
            with torch.autocast("cuda", dtype=compute_dtype):
                raws = generate_batch_single_img(model, processor, imgs, prompts, max_new_tokens=240)
            for r, im, raw in zip(batch_r, imgs, raws):
                boxes = parse_grounding_boxes(raw, im.size[0], im.size[1])
                boxes.sort(key=lambda b: (CUE_PRIORITY.get(b["label"], 99), -((b["bbox_1000"][2] - b["bbox_1000"][0]) * (b["bbox_1000"][3] - b["bbox_1000"][1]))))
                g6_raw_map[r["id"]] = (boxes, raw)
            if (i + len(batch_r)) % 80 < bs_g or (i + len(batch_r)) == len(g_todo):
                print(f"  Pass 1A: {i + len(batch_r)}/{len(g_todo)} ({(time.monotonic()-tp1)/60:.1f}m)", flush=True)

        need_open = [r for r in g_todo if not g6_raw_map[r["id"]][0]]
        print(f"\n--- Pass 1B: Zero-Sky Open-Ended Fallback on {len(need_open)}/{len(g_todo)} images ---", flush=True)
        open_raw_map = {}
        tp1b = time.monotonic()
        for i in range(0, len(need_open), bs_g):
            batch_r = need_open[i:i + bs_g]
            imgs = [load_clean_image(img_dir / f"{r['id']}.jpg", max_edge=768) for r in batch_r]
            prompts = []
            for r in batch_r:
                cands = []
                for cl in r["kde_distribution"]["clusters"]:
                    cc = cl["country"]
                    if cc not in cands:
                        cands.append(cc)
                cnames = [f"{cc_names.get(c, c)} ({c})" for c in cands[:5]]
                prompts.append(build_open_harvest_prompt(cnames))
            with torch.autocast("cuda", dtype=compute_dtype):
                raws = generate_batch_single_img(model, processor, imgs, prompts, max_new_tokens=240)
            for r, raw in zip(batch_r, raws):
                boxes = [b for b in parse_and_filter_local_boxes(raw) if not CAMERA_META_PAT.search(b.get("label", ""))]
                open_raw_map[r["id"]] = (boxes, raw)
        print(f"  Pass 1B finished in {(time.monotonic()-tp1b)/60:.1f}m", flush=True)

        new_g_rows = []
        for r in g_todo:
            b6, raw6 = g6_raw_map[r["id"]]
            if b6:
                rec = {"id": r["id"], "source": "g6", "boxes": b6[:4], "raw_g6": raw6}
            else:
                bo, rawo = open_raw_map.get(r["id"], ([], ""))
                rec = {"id": r["id"], "source": "open_fallback" if bo else "none", "boxes": bo[:4], "raw_g6": raw6, "raw_open": rawo}
            g_done[r["id"]] = rec
            new_g_rows.append(rec)
        append_jsonl(g_path, new_g_rows)
    src_counts = Counter(g_done[r["id"]]["source"] for r in vlm_rows)
    print(f"Pass 1 Hybrid Grounding complete: {dict(src_counts)}", flush=True)
    torch.cuda.empty_cache()

    # Pass 2: Attach Locked `Hier-Fovea Ep1` LM LoRA (zero reload!) & run exact Stage 16 `run_pass2_eval`
    adapter_dir = in_dir / "hier_ep1_adapter"
    print(f"\n--- Pass 2: Attaching Locked Hier-Fovea Ep1 LoRA from {adapter_dir} ---", flush=True)
    peft_model = PeftModel.from_pretrained(model, str(adapter_dir)).eval()
    hf_path = out_dir / "hier_fovea_500.jsonl"
    run_pass2_eval(
        peft_model, processor, vlm_rows, g_done, img_dir, cc_names, digit_ids, compute_dtype,
        hf_path, mode="direct", tag="hier_ep1_blind_500", batch_size=bs2, score_logits=True,
    )

    hf_map = load_done_map(hf_path)
    for sp in ("blind_natural_500", "blind_stratified_500"):
        sub_ids = [r["id"] for r in vlm_rows if r["split"] == sp]
        sub = [hf_map[i] for i in sub_ids if hf_map[i]["distance_km"] is not None]
        gs1 = float(np.mean([geoscore(x["distance_km"]) for x in sub]))
        cc1 = 100.0 * np.mean([x["guess_country"] == x["true_country"] for x in sub])
        med1 = float(np.median([x["distance_km"] for x in sub]))
        print(f"  [Stage D] Hier-Fovea Ep1 (1p) {sp} (n={len(sub)}): GS={gs1:.1f}, cc={cc1:.1f}%, med={med1:.1f}km", flush=True)

    del peft_model, model, processor
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Stage D] Done in {(time.monotonic()-t0)/60:.2f} min.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    t_all = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = args.output_dir / "_runtime"
    runtime_dir.mkdir(exist_ok=True)
    img_dir = runtime_dir / "images"
    img_dir.mkdir(exist_ok=True)

    # Extract & SHA-256 verify all 1,000 blind test JPEGs
    with ZipFile(args.input_dir / "blind-test-1000.zip") as z:
        rows = [json.loads(l) for l in z.read("test.jsonl").decode("utf-8").splitlines() if l.strip()]
        for r in rows:
            dst = img_dir / f"{r['id']}.jpg"
            if not dst.exists():
                payload = z.read(r["image"])
                if hashlib.sha256(payload).hexdigest() != r["sha256"]:
                    raise ValueError(f"SHA mismatch for {r['id']}")
                dst.write_bytes(payload)
    print(f"Verified {len(rows)} blind_test_1000 images on {torch.cuda.get_device_name(0)}.", flush=True)

    cc_names = json.loads((args.input_dir / "country_names.json").read_text(encoding="utf-8"))

    # Execute all 4 sequential stages
    stage_a_osv5m(rows, img_dir, runtime_dir, args.output_dir)
    ms_rows = stage_b_system1(rows, img_dir, args.input_dir, args.output_dir, cc_names)
    stage_c_geocuenet(rows, img_dir, args.input_dir, args.output_dir)
    stage_d_system2_vlm(ms_rows, img_dir, args.input_dir, args.output_dir, cc_names)

    print(f"\nCompleted One-Shot blind_test_1000 Evaluation in {(time.monotonic()-t_all)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
