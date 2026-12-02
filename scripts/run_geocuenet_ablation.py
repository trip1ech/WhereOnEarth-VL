"""3x3 Visual Backbone Ablation Worker (Colab L4 — ~13-15 min total, ZERO GroundingDINO waste!).

Directly answers: "Can StreetCLIP alone do object-level Geo-Contrastive learning, or does
DINOv2 genuinely add complementary fine-grained geometry?"

Evaluates all 9 cells of the exact controlled 3x3 matrix on identical 13,984 crops (20 categories,
2,492 creator-disjoint images across 184 countries) + 381 AH66 20-cue crops + 127 AH66 MCQ crops:
  Backbones:
    1. StreetCLIP-Only (geolocal/StreetCLIP ViT-L/14, 768-d; zero extra vision model!)
    2. DINOv2-Only     (facebook/dinov2-base CLS+patch, 1536-d; pure self-supervised geometry)
    3. Dual            (DINOv2 1536-d + StreetCLIP 768-d = 2304-d)
  Training Regimes:
    A. Frozen kNN (0 trainable params)
    B. Same-Category Geo-SupCon Projector (GeoCueProjector, 35 epochs)
    C. End-to-End Top-Blocks Pixel ViT Fine-Tuning (8 epochs):
       - C1: StreetCLIP ViT-L/14 top-2 encoder layers (22, 23) + post_layernorm + visual_projection (~26M)
       - C2: DINOv2-base top-3 encoder layers (9, 10, 11) + layernorm (~21M)
       - C3: Dual (DINOv2 top-3 unfrozen + frozen StreetCLIP anchor)
"""
import argparse
import gc
import hashlib
import io
import json
import math
import queue
import random
import threading
import time
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from transformers import AutoImageProcessor, AutoModel, CLIPModel, CLIPProcessor

from run_geocuenet_pilot import (
    DINO_ID,
    SEED,
    STREETCLIP_ID,
    GeoCueProjector,
    build_same_category_batches,
    clean_pil,
    crop_square_224,
    download_shard_images,
    eval_ah66_isolated_mcq,
    eval_per_category_val,
    knn_country_probs,
    map_open_label_to_20,
    pil_to_jpeg_bytes,
    same_category_geo_supcon_loss,
    set_seed,
)


def make_gpu_norm(image_mean, image_std):
    mean = torch.tensor(image_mean, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
    std = torch.tensor(image_std, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
    return mean, std


def jpegs_to_gpu_tensor(jpeg_list, size: int, mean, std, rng=None, augment: bool = False):
    arrs = []
    for jb in jpeg_list:
        im = Image.open(io.BytesIO(jb)).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.Resampling.BICUBIC)
        if augment and rng is not None:
            im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.90, 1.10))
            im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.90, 1.10))
        arrs.append(np.asarray(im, dtype=np.uint8))
    t = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to("cuda", non_blocking=True).float() / 255.0
    return (t - mean) / std


@torch.inference_mode()
def fast_extract_dino(dino_model, mean, std, jpeg_list, batch_size: int = 256):
    chunks = []
    for s in range(0, len(jpeg_list), batch_size):
        pix = jpegs_to_gpu_tensor(jpeg_list[s:s + batch_size], 224, mean, std)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = dino_model(pixel_values=pix).last_hidden_state
            c = F.normalize(out[:, 0, :].float(), dim=-1)
            m = F.normalize(out[:, 1:, :].mean(dim=1).float(), dim=-1)
            feat = F.normalize(torch.cat([c, m], dim=-1), dim=-1)
        chunks.append(feat.cpu().numpy().astype(np.float16))
    return np.concatenate(chunks, axis=0)


@torch.inference_mode()
def fast_extract_streetclip(sc_model, mean, std, jpeg_list, img_size: int, batch_size: int = 128):
    chunks = []
    for s in range(0, len(jpeg_list), batch_size):
        pix = jpegs_to_gpu_tensor(jpeg_list[s:s + batch_size], img_size, mean, std)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feat = sc_model.get_image_features(pixel_values=pix)
            if not isinstance(feat, torch.Tensor):
                feat = feat.pooler_output if hasattr(feat, "pooler_output") else feat[0]
            feat = F.normalize(feat.float(), dim=-1)
        chunks.append(feat.cpu().numpy().astype(np.float16))
    return np.concatenate(chunks, axis=0)


def train_and_eval_projector(
    tag: str,
    x_p_np: np.ndarray,
    x_ah20_np: np.ndarray,
    x_mcq_np: np.ndarray,
    tr_idx,
    va_idx,
    tr_meta,
    va_meta,
    tr_cats,
    va_cats,
    all_cats,
    ah20_cats,
    mcq_cats,
    tr_creators,
    va_creators,
    all_creators,
    tr_ccs,
    all_ccs,
    cc_vocab,
    cc_to_id,
    cr_to_id,
    cat_id_list,
    ah_mcq_spec,
    epochs: int = 35,
):
    in_dim = x_p_np.shape[1]
    x_all_t = torch.from_numpy(x_p_np.astype(np.float32))
    x_tr = x_all_t[tr_idx].to("cuda")
    c_tr = torch.tensor(tr_cats, dtype=torch.long, device="cuda")
    cc_tr = torch.tensor([cc_to_id[m["country"]] for m in tr_meta], dtype=torch.long, device="cuda")
    cr_tr = torch.tensor([cr_to_id[m["attribution"]] for m in tr_meta], dtype=torch.long, device="cuda")
    lat_tr = torch.tensor([math.radians(m["latitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")
    lon_tr = torch.tensor([math.radians(m["longitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")

    proj = GeoCueProjector(in_dim=in_dim, out_dim=512, n_cats=len(cat_id_list), n_countries=len(cc_vocab), dropout=0.25).to("cuda")
    opt = torch.optim.AdamW(proj.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = random.Random(SEED)

    best_state, best_score = None, -1.0
    for ep in range(1, epochs + 1):
        proj.train()
        for b in build_same_category_batches(tr_cats, batch_size=256, cats_per_batch=4, rng=rng):
            bi = torch.tensor(b, dtype=torch.long, device="cuda")
            opt.zero_grad(set_to_none=True)
            emb, cc_log, sc = proj(x_tr[bi], c_tr[bi])
            loss, _, _ = same_category_geo_supcon_loss(emb, cc_log, c_tr[bi], cc_tr[bi], cr_tr[bi], lat_tr[bi], lon_tr[bi], sc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep in (10, 20, 30, epochs):
            proj.eval()
            with torch.inference_mode():
                e_all, _, _ = proj(x_all_t.to("cuda"), torch.tensor(all_cats, dtype=torch.long, device="cuda"))
                e_np = e_all.cpu().numpy().astype(np.float32)
            vd, _ = knn_country_probs(e_np[va_idx], va_cats, va_creators, e_np[tr_idx], tr_cats, tr_ccs, tr_creators)
            vr = eval_per_category_val(va_meta, vd, cat_id_list)
            score = vr["top1_pct"] + 0.35 * vr["top5_pct"]
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}

    proj.load_state_dict(best_state)
    proj.eval()
    with torch.inference_mode():
        e_p, _, _ = proj(x_all_t.to("cuda"), torch.tensor(all_cats, dtype=torch.long, device="cuda"))
        e_p = e_p.cpu().numpy().astype(np.float32)
        e_ah20, cc_ah20, _ = proj(torch.from_numpy(x_ah20_np.astype(np.float32)).to("cuda"), torch.tensor(ah20_cats, dtype=torch.long, device="cuda"))
        e_ah20 = e_ah20.cpu().numpy().astype(np.float32)
        aux_ah20 = F.softmax(cc_ah20.float(), dim=-1).cpu().numpy()
        e_mcq, cc_mcq, _ = proj(torch.from_numpy(x_mcq_np.astype(np.float32)).to("cuda"), torch.tensor(mcq_cats, dtype=torch.long, device="cuda"))
        e_mcq = e_mcq.cpu().numpy().astype(np.float32)
        aux_mcq_arr = F.softmax(cc_mcq.float(), dim=-1).cpu().numpy()

    aux_mcq = [{cc_vocab[j]: float(pr) for j, pr in enumerate(row)} for row in aux_mcq_arr]
    va_d, _ = knn_country_probs(e_p[va_idx], va_cats, va_creators, e_p[tr_idx], tr_cats, tr_ccs, tr_creators)
    val_res = eval_per_category_val(va_meta, va_d, cat_id_list)
    mcq_d, _ = knn_country_probs(e_mcq, mcq_cats, np.array([""] * len(mcq_cats)), e_p, all_cats, all_ccs, all_creators)
    mcq_knn, _ = eval_ah66_isolated_mcq(ah_mcq_spec, mcq_d, None, 0.0)
    mcq_hyb, mcq_per = eval_ah66_isolated_mcq(ah_mcq_spec, mcq_d, aux_mcq, 0.35)
    ah20_d, _ = knn_country_probs(e_ah20, ah20_cats, np.array([""] * len(ah20_cats)), e_p, all_cats, all_ccs, all_creators)
    print(f"  [{tag:20s}] Val20: Top1={val_res['top1_pct']:5.2f}%, Top5={val_res['top5_pct']:5.2f}% | MCQ kNN={mcq_knn} | kNN+Aux={mcq_hyb}", flush=True)
    return {
        "val20": val_res,
        "mcq_knn": mcq_knn,
        "mcq_hyb": mcq_hyb,
        "mcq_per": mcq_per,
        "ah20_knn": ah20_d,
        "ah20_aux": aux_ah20,
        "best_state": best_state,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--proj-epochs", type=int, default=35)
    parser.add_argument("--vit-epochs", type=int, default=8)
    args = parser.parse_args()

    set_seed(SEED)
    t0 = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.output_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    tax = json.loads((args.input_dir / "geoguessr_cue_taxonomy.json").read_text(encoding="utf-8"))
    cat_id_list = [c["id"] for g in tax["detector_groups"] for c in g["categories"]]
    cat_to_idx = {cid: i for i, cid in enumerate(cat_id_list)}

    manifest = [json.loads(l) for l in (args.input_dir / "pilot_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    manifest_by_id = {r["id"]: r for r in manifest}
    pilot_meta = [json.loads(l) for l in (args.input_dir / "pilot_crops_meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ah20_meta = [json.loads(l) for l in (args.input_dir / "ah20_crops_meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ah_rows = [json.loads(l) for l in (args.input_dir / "author_holdout_multiscale.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ah_mcq_spec = [json.loads(l) for l in (args.input_dir / "base_8b_ah66_isolated_mcq.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # =========================================================================
    # STEP 1: Fast Crop Materialization (ZERO GroundingDINO! Reuses exact 13,984 boxes!)
    # =========================================================================
    print(f"=== Step 1: Fast Re-Cropping {len(pilot_meta)} exact pilot boxes + {len(ah20_meta)} AH66 boxes (0 GroundingDINO!) ===", flush=True)
    t_c = time.monotonic()
    ah_imgs = {}
    with zipfile.ZipFile(args.input_dir / "author-holdout-eval.zip") as z:
        for r in ah_rows:
            payload = z.read(r["image"])
            if hashlib.sha256(payload).hexdigest() != r["sha256"]:
                raise ValueError(f"AH66 SHA mismatch: {r['id']}")
            ah_imgs[r["id"]] = clean_pil(payload, max_edge=768)

    ah20_jpegs = []
    for m in ah20_meta:
        im = ah_imgs[m["id"]]
        w, h = im.size
        b = m["bbox_1000"]
        ah20_jpegs.append(pil_to_jpeg_bytes(crop_square_224(im, [b[0]/1000*w, b[1]/1000*h, b[2]/1000*w, b[3]/1000*h], pad_frac=0.08), quality=85))

    mcq_meta, mcq_jpegs = [], []
    for item in ah_mcq_spec:
        im = ah_imgs[item["id"]]
        w, h = im.size
        b = item["bbox_1000"]
        cid = map_open_label_to_20(item["label"])
        mcq_meta.append({"id": item["id"], "crop_idx": item["crop_idx"], "cat_id": cid, "cat_idx": cat_to_idx[cid], "is_text_like": item["is_text_like"]})
        mcq_jpegs.append(pil_to_jpeg_bytes(crop_square_224(im, [b[0]/1000*w, b[1]/1000*h, b[2]/1000*w, b[3]/1000*h], pad_frac=0.08), quality=88))

    # Index pilot crops by parent image ID & stream 30 OSV-5M shards cleanly
    crops_by_img = defaultdict(list)
    for idx, m in enumerate(pilot_meta):
        crops_by_img[m["id"]].append((idx, m["bbox_1000"]))
    by_slot = defaultdict(list)
    for rid in crops_by_img:
        r = manifest_by_id[rid]
        by_slot[int(r["slot"])].append(r)
    slots = sorted(by_slot.keys())

    pilot_jpegs = [None] * len(pilot_meta)
    q_shards = queue.Queue(maxsize=3)
    dl_err = []

    def producer():
        try:
            for sl in slots:
                q_shards.put(download_shard_images(sl, by_slot[sl], tmp_dir))
        except Exception as e:
            dl_err.append(e)
        finally:
            q_shards.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()
    while True:
        item = q_shards.get()
        if item is None:
            break
        sl, s_rows, s_imgs = item
        for r, im in zip(s_rows, s_imgs):
            w, h = im.size
            for idx, b in crops_by_img[r["id"]]:
                pilot_jpegs[idx] = pil_to_jpeg_bytes(crop_square_224(im, [b[0]/1000*w, b[1]/1000*h, b[2]/1000*w, b[3]/1000*h], pad_frac=0.08), quality=85)
        if sl % 10 == 9 or sl == slots[-1]:
            print(f"  [Stream] shard {sl:02d}/{slots[-1]:02d} ({(time.monotonic()-t_c)/60:.1f}m)", flush=True)
    th.join()
    if dl_err:
        raise dl_err[0]
    assert all(x is not None for x in pilot_jpegs), "Missing pilot crop bytes!"
    print(f"Materialized all {len(pilot_jpegs)} exact crops in {(time.monotonic()-t_c)/60:.2f}m!", flush=True)

    # =========================================================================
    # STEP 2: Fast GPU-Normalized Frozen Feature Extraction (DINOv2 + StreetCLIP)
    # =========================================================================
    print(f"\n=== Step 2: Fast GPU Feature Extraction ({DINO_ID} + {STREETCLIP_ID}) ===", flush=True)
    t_e = time.monotonic()
    dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)
    dino_mean, dino_std = make_gpu_norm(dino_proc.image_mean, dino_proc.image_std)
    dino_model = AutoModel.from_pretrained(DINO_ID).to("cuda").eval()

    sc_proc = CLIPProcessor.from_pretrained(STREETCLIP_ID)
    sc_ip = sc_proc.image_processor
    sc_mean, sc_std = make_gpu_norm(sc_ip.image_mean, sc_ip.image_std)
    sc_size = sc_ip.crop_size["height"] if isinstance(sc_ip.crop_size, dict) else int(sc_ip.crop_size)
    sc_model = CLIPModel.from_pretrained(STREETCLIP_ID).to("cuda").eval()
    print(f"  Loaded backbones (StreetCLIP img_size={sc_size}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    p_dino = fast_extract_dino(dino_model, dino_mean, dino_std, pilot_jpegs, batch_size=256)
    ah20_dino = fast_extract_dino(dino_model, dino_mean, dino_std, ah20_jpegs, batch_size=256)
    mcq_dino = fast_extract_dino(dino_model, dino_mean, dino_std, mcq_jpegs, batch_size=256)

    p_sc = fast_extract_streetclip(sc_model, sc_mean, sc_std, pilot_jpegs, sc_size, batch_size=128)
    ah20_sc = fast_extract_streetclip(sc_model, sc_mean, sc_std, ah20_jpegs, sc_size, batch_size=128)
    mcq_sc = fast_extract_streetclip(sc_model, sc_mean, sc_std, mcq_jpegs, sc_size, batch_size=128)
    print(f"  Extracted DINOv2 {p_dino.shape} + StreetCLIP {p_sc.shape} in {(time.monotonic()-t_e)/60:.2f}m!", flush=True)

    # Indices & labels
    tr_idx = np.array([i for i, m in enumerate(pilot_meta) if m["split"] == "train"], dtype=np.int64)
    va_idx = np.array([i for i, m in enumerate(pilot_meta) if m["split"] == "val"], dtype=np.int64)
    tr_meta = [pilot_meta[i] for i in tr_idx]
    va_meta = [pilot_meta[i] for i in va_idx]
    tr_cats = np.array([m["cat_idx"] for m in tr_meta], dtype=np.int64)
    va_cats = np.array([m["cat_idx"] for m in va_meta], dtype=np.int64)
    all_cats = np.array([m["cat_idx"] for m in pilot_meta], dtype=np.int64)
    ah20_cats = np.array([m["cat_idx"] for m in ah20_meta], dtype=np.int64)
    mcq_cats = np.array([m["cat_idx"] for m in mcq_meta], dtype=np.int64)
    tr_creators = np.array([m["attribution"] for m in tr_meta])
    va_creators = np.array([m["attribution"] for m in va_meta])
    all_creators = np.array([m["attribution"] for m in pilot_meta])
    tr_ccs = [m["country"] for m in tr_meta]
    all_ccs = [m["country"] for m in pilot_meta]
    cc_vocab = sorted({m["country"] for m in pilot_meta})
    cc_to_id = {c: i for i, c in enumerate(cc_vocab)}
    cr_to_id = {c: i for i, c in enumerate(sorted({m["attribution"] for m in pilot_meta}))}

    def norm_cat(d_a, s_a):
        x = np.concatenate([d_a.astype(np.float32), s_a.astype(np.float32)], axis=-1)
        x /= np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))
        return x

    # =========================================================================
    # STEP 3: Row A (Frozen kNN Baselines: SC-Only, DINO-Only, Dual)
    # =========================================================================
    print("\n=== Step 3: Row A — Frozen kNN Baselines ===", flush=True)
    results = {}
    mcq_preds_all = {}
    ah20_preds_all = {}
    for tag, xp, xah, xmq in [
        ("A_SC_frozen", p_sc.astype(np.float32), ah20_sc.astype(np.float32), mcq_sc.astype(np.float32)),
        ("A_DINO_frozen", p_dino.astype(np.float32), ah20_dino.astype(np.float32), mcq_dino.astype(np.float32)),
        ("A_DUAL_frozen", norm_cat(p_dino, p_sc), norm_cat(ah20_dino, ah20_sc), norm_cat(mcq_dino, mcq_sc)),
    ]:
        vd, _ = knn_country_probs(xp[va_idx], va_cats, va_creators, xp[tr_idx], tr_cats, tr_ccs, tr_creators)
        vr = eval_per_category_val(va_meta, vd, cat_id_list)
        md, _ = knn_country_probs(xmq, mcq_cats, np.array([""] * len(mcq_cats)), xp, all_cats, all_ccs, all_creators)
        mr, mper = eval_ah66_isolated_mcq(ah_mcq_spec, md)
        ad, _ = knn_country_probs(xah, ah20_cats, np.array([""] * len(ah20_cats)), xp, all_cats, all_ccs, all_creators)
        results[tag] = {"val20": vr, "mcq_knn": mr}
        mcq_preds_all[tag] = mper
        ah20_preds_all[tag] = {"knn": ad, "aux": None}
        print(f"  [{tag:20s}] Val20: Top1={vr['top1_pct']:5.2f}%, Top5={vr['top5_pct']:5.2f}% | MCQ kNN={mr}", flush=True)

    # =========================================================================
    # STEP 4: Row B (Same-Category Geo-SupCon Projector: SC-Only, DINO-Only, Dual)
    # =========================================================================
    print(f"\n=== Step 4: Row B — GeoCueProjector ({args.proj_epochs} epochs, Same-Category Geo-SupCon) ===", flush=True)
    common_args = (
        tr_idx, va_idx, tr_meta, va_meta, tr_cats, va_cats, all_cats, ah20_cats, mcq_cats,
        tr_creators, va_creators, all_creators, tr_ccs, all_ccs, cc_vocab, cc_to_id, cr_to_id,
        cat_id_list, ah_mcq_spec, args.proj_epochs,
    )
    b1 = train_and_eval_projector("B1_SC_proj", p_sc, ah20_sc, mcq_sc, *common_args)
    b2 = train_and_eval_projector("B2_DINO_proj", p_dino, ah20_dino, mcq_dino, *common_args)
    b3 = train_and_eval_projector(
        "B3_DUAL_proj",
        np.concatenate([p_dino, p_sc], axis=-1),
        np.concatenate([ah20_dino, ah20_sc], axis=-1),
        np.concatenate([mcq_dino, mcq_sc], axis=-1),
        *common_args,
    )
    for tag, obj in [("B1_SC_proj", b1), ("B2_DINO_proj", b2), ("B3_DUAL_proj", b3)]:
        results[tag] = {"val20": obj["val20"], "mcq_knn": obj["mcq_knn"], "mcq_hyb": obj["mcq_hyb"]}
        mcq_preds_all[tag] = obj["mcq_per"]
        ah20_preds_all[tag] = {"knn": obj["ah20_knn"], "aux": obj["ah20_aux"]}

    # =========================================================================
    # STEP 5: Row C (End-to-End Top-Blocks Pixel ViT Fine-Tuning: C1 SC-Only, C2 DINO-Only, C3 Dual)
    # =========================================================================
    print(f"\n=== Step 5: Row C — End-to-End Top-Blocks Pixel Fine-Tuning ({args.vit_epochs} epochs) ===", flush=True)
    c_tr_t = torch.tensor(tr_cats, dtype=torch.long, device="cuda")
    cc_tr_t = torch.tensor([cc_to_id[m["country"]] for m in tr_meta], dtype=torch.long, device="cuda")
    cr_tr_t = torch.tensor([cr_to_id[m["attribution"]] for m in tr_meta], dtype=torch.long, device="cuda")
    lat_tr_t = torch.tensor([math.radians(m["latitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")
    lon_tr_t = torch.tensor([math.radians(m["longitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")

    # --- C1: StreetCLIP-Only Pixel Fine-Tune (Top-2 ViT-L/14 layers + post_layernorm + visual_projection) ---
    print("  -> Training C1_SC_vit (StreetCLIP ViT-L/14 top-2 blocks + GeoCueProjector)...", flush=True)
    t_c1 = time.monotonic()
    n_sc_layers = int(sc_model.config.vision_config.num_hidden_layers)
    top_sc_tags = (f"vision_model.encoder.layers.{n_sc_layers - 2}.", f"vision_model.encoder.layers.{n_sc_layers - 1}.")
    for n, p in sc_model.named_parameters():
        p.requires_grad_(False)
        if (
            any(tag in n for tag in top_sc_tags)
            or "vision_model.post_layernorm" in n
            or "visual_projection" in n
        ):
            p.requires_grad_(True)
    sc_vit_params = [p for p in sc_model.parameters() if p.requires_grad]
    assert len(sc_vit_params) > 0, f"No StreetCLIP vision params matched! Sample names: {[n for n, _ in list(sc_model.named_parameters())[:12]]}"
    print(f"     Unfrozen StreetCLIP top-2 (layers {n_sc_layers-2},{n_sc_layers-1}) params: {sum(p.numel() for p in sc_vit_params)/1e6:.2f}M", flush=True)
    proj_c1 = GeoCueProjector(in_dim=768, out_dim=512, n_cats=len(cat_id_list), n_countries=len(cc_vocab), dropout=0.25).to("cuda")
    proj_c1.load_state_dict(b1["best_state"])
    opt_c1 = torch.optim.AdamW([
        {"params": sc_vit_params, "lr": 1.5e-5, "weight_decay": 1e-2},
        {"params": proj_c1.parameters(), "lr": 2.5e-4, "weight_decay": 2e-2},
    ])
    sched_c1 = torch.optim.lr_scheduler.CosineAnnealingLR(opt_c1, T_max=args.vit_epochs)
    rng_c = random.Random(SEED)

    def encode_c1(jpegs, cats_arr):
        sc_model.eval()
        proj_c1.eval()
        el, al = [], []
        with torch.inference_mode():
            for s in range(0, len(jpegs), 96):
                pix = jpegs_to_gpu_tensor(jpegs[s:s + 96], sc_size, sc_mean, sc_std)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    f = sc_model.get_image_features(pixel_values=pix)
                    if not isinstance(f, torch.Tensor):
                        f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
                    f = F.normalize(f.float(), dim=-1)
                    e, ccl, _ = proj_c1(f, torch.tensor(cats_arr[s:s + 96], dtype=torch.long, device="cuda"))
                el.append(e.cpu().numpy().astype(np.float32))
                al.append(F.softmax(ccl.float(), dim=-1).cpu().numpy())
        return np.concatenate(el, axis=0), np.concatenate(al, axis=0)

    best_c1_sc, best_c1_pack = -1.0, None
    for ep in range(1, args.vit_epochs + 1):
        sc_model.train()
        proj_c1.train()
        for b in build_same_category_batches(tr_cats, batch_size=64, cats_per_batch=2, rng=rng_c):
            bi_l = torch.tensor(b, dtype=torch.long, device="cuda")
            pix = jpegs_to_gpu_tensor([pilot_jpegs[int(gi)] for gi in tr_idx[b]], sc_size, sc_mean, sc_std, rng=rng_c, augment=True)
            opt_c1.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                f = sc_model.get_image_features(pixel_values=pix)
                if not isinstance(f, torch.Tensor):
                    f = f.pooler_output if hasattr(f, "pooler_output") else f[0]
                f = F.normalize(f.float(), dim=-1)
                emb, ccl, sc = proj_c1(f, c_tr_t[bi_l])
                loss, _, _ = same_category_geo_supcon_loss(emb, ccl, c_tr_t[bi_l], cc_tr_t[bi_l], cr_tr_t[bi_l], lat_tr_t[bi_l], lon_tr_t[bi_l], sc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(sc_vit_params) + list(proj_c1.parameters()), 1.0)
            opt_c1.step()
        sched_c1.step()
        if ep in (4, args.vit_epochs):
            ep_p, _ = encode_c1(pilot_jpegs, all_cats)
            vd, _ = knn_country_probs(ep_p[va_idx], va_cats, va_creators, ep_p[tr_idx], tr_cats, tr_ccs, tr_creators)
            vr = eval_per_category_val(va_meta, vd, cat_id_list)
            print(f"     [C1_SC_vit ep {ep}/{args.vit_epochs}] Val20 Top1={vr['top1_pct']:.2f}%, Top5={vr['top5_pct']:.2f}% ({(time.monotonic()-t_c1)/60:.1f}m)", flush=True)
            sc_val = vr["top1_pct"] + 0.35 * vr["top5_pct"]
            if sc_val > best_c1_sc:
                best_c1_sc = sc_val
                e_ah, aux_ah = encode_c1(ah20_jpegs, ah20_cats)
                e_mq, aux_mq = encode_c1(mcq_jpegs, mcq_cats)
                best_c1_pack = (ep_p, e_ah, aux_ah, e_mq, aux_mq, vr)

    c1_p, c1_ah, c1_ah_aux, c1_mq, c1_mq_aux, c1_vr = best_c1_pack
    c1_mq_d, _ = knn_country_probs(c1_mq, mcq_cats, np.array([""] * len(mcq_cats)), c1_p, all_cats, all_ccs, all_creators)
    c1_knn, _ = eval_ah66_isolated_mcq(ah_mcq_spec, c1_mq_d)
    c1_hyb, c1_per = eval_ah66_isolated_mcq(ah_mcq_spec, c1_mq_d, [{cc_vocab[j]: float(pr) for j, pr in enumerate(r)} for r in c1_mq_aux], 0.35)
    c1_ah_d, _ = knn_country_probs(c1_ah, ah20_cats, np.array([""] * len(ah20_cats)), c1_p, all_cats, all_ccs, all_creators)
    results["C1_SC_vit"] = {"val20": c1_vr, "mcq_knn": c1_knn, "mcq_hyb": c1_hyb}
    mcq_preds_all["C1_SC_vit"] = c1_per
    ah20_preds_all["C1_SC_vit"] = {"knn": c1_ah_d, "aux": c1_ah_aux}
    print(f"  [C1_SC_vit BEST      ] Val20: Top1={c1_vr['top1_pct']:5.2f}%, Top5={c1_vr['top5_pct']:5.2f}% | MCQ kNN={c1_knn} | kNN+Aux={c1_hyb}", flush=True)

    del sc_model, proj_c1, opt_c1
    gc.collect()
    torch.cuda.empty_cache()

    # --- Helper to run C2 (DINOv2-Only) & C3 (Dual DINOv2+Frozen SC) cleanly from fresh DINOv2 weights ---
    sc_tr_t = torch.from_numpy(p_sc[tr_idx].astype(np.float32)).to("cuda")

    def run_dino_vit_arm(tag: str, use_sc_anchor: bool, init_state):
        print(f"  -> Training {tag} (DINOv2-base top-3 blocks, use_sc_anchor={use_sc_anchor})...", flush=True)
        t_arm = time.monotonic()
        dm = AutoModel.from_pretrained(DINO_ID).to("cuda")
        for n, p in dm.named_parameters():
            p.requires_grad_(False)
            if any(f"layer.{k}." in n for k in (9, 10, 11)) or n.startswith("layernorm"):
                p.requires_grad_(True)
        v_params = [p for p in dm.parameters() if p.requires_grad]
        assert len(v_params) > 0, f"No DINOv2 params matched! Sample names: {[n for n, _ in list(dm.named_parameters())[:12]]}"
        print(f"     Unfrozen DINOv2 top-3 params: {sum(p.numel() for p in v_params)/1e6:.2f}M", flush=True)
        in_d = 2304 if use_sc_anchor else 1536
        pr = GeoCueProjector(in_dim=in_d, out_dim=512, n_cats=len(cat_id_list), n_countries=len(cc_vocab), dropout=0.25).to("cuda")
        pr.load_state_dict(init_state)
        opt_a = torch.optim.AdamW([
            {"params": v_params, "lr": 3e-5, "weight_decay": 1e-2},
            {"params": pr.parameters(), "lr": 3e-4, "weight_decay": 2e-2},
        ])
        sched_a = torch.optim.lr_scheduler.CosineAnnealingLR(opt_a, T_max=args.vit_epochs)
        rng_a = random.Random(SEED)

        def encode_arm(jpegs, sc_np, cats_arr):
            dm.eval()
            pr.eval()
            el, al = [], []
            with torch.inference_mode():
                for s in range(0, len(jpegs), 128):
                    pix = jpegs_to_gpu_tensor(jpegs[s:s + 128], 224, dino_mean, dino_std)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        out = dm(pixel_values=pix).last_hidden_state
                        df = F.normalize(torch.cat([
                            F.normalize(out[:, 0, :].float(), dim=-1),
                            F.normalize(out[:, 1:, :].mean(dim=1).float(), dim=-1),
                        ], dim=-1), dim=-1)
                        xf = torch.cat([df, torch.from_numpy(sc_np[s:s + 128].astype(np.float32)).to("cuda")], dim=-1) if use_sc_anchor else df
                        e, ccl, _ = pr(xf, torch.tensor(cats_arr[s:s + 128], dtype=torch.long, device="cuda"))
                    el.append(e.cpu().numpy().astype(np.float32))
                    al.append(F.softmax(ccl.float(), dim=-1).cpu().numpy())
            return np.concatenate(el, axis=0), np.concatenate(al, axis=0)

        best_sc_v, best_pack = -1.0, None
        for ep in range(1, args.vit_epochs + 1):
            dm.train()
            pr.train()
            for b in build_same_category_batches(tr_cats, batch_size=96, cats_per_batch=3, rng=rng_a):
                bi_l = torch.tensor(b, dtype=torch.long, device="cuda")
                pix = jpegs_to_gpu_tensor([pilot_jpegs[int(gi)] for gi in tr_idx[b]], 224, dino_mean, dino_std, rng=rng_a, augment=True)
                opt_a.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = dm(pixel_values=pix).last_hidden_state
                    df = F.normalize(torch.cat([
                        F.normalize(out[:, 0, :].float(), dim=-1),
                        F.normalize(out[:, 1:, :].mean(dim=1).float(), dim=-1),
                    ], dim=-1), dim=-1)
                    xf = torch.cat([df, sc_tr_t[bi_l]], dim=-1) if use_sc_anchor else df
                    emb, ccl, sc = pr(xf, c_tr_t[bi_l])
                    loss, _, _ = same_category_geo_supcon_loss(emb, ccl, c_tr_t[bi_l], cc_tr_t[bi_l], cr_tr_t[bi_l], lat_tr_t[bi_l], lon_tr_t[bi_l], sc)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(list(v_params) + list(pr.parameters()), 1.0)
                opt_a.step()
            sched_a.step()
            if ep in (4, args.vit_epochs):
                ep_p, _ = encode_arm(pilot_jpegs, p_sc, all_cats)
                vd, _ = knn_country_probs(ep_p[va_idx], va_cats, va_creators, ep_p[tr_idx], tr_cats, tr_ccs, tr_creators)
                vr = eval_per_category_val(va_meta, vd, cat_id_list)
                print(f"     [{tag} ep {ep}/{args.vit_epochs}] Val20 Top1={vr['top1_pct']:.2f}%, Top5={vr['top5_pct']:.2f}% ({(time.monotonic()-t_arm)/60:.1f}m)", flush=True)
                sc_v = vr["top1_pct"] + 0.35 * vr["top5_pct"]
                if sc_v > best_sc_v:
                    best_sc_v = sc_v
                    e_ah, aux_ah = encode_arm(ah20_jpegs, ah20_sc, ah20_cats)
                    e_mq, aux_mq = encode_arm(mcq_jpegs, mcq_sc, mcq_cats)
                    best_pack = (ep_p, e_ah, aux_ah, e_mq, aux_mq, vr)

        del dm, pr, opt_a
        gc.collect()
        torch.cuda.empty_cache()

        ep_p, e_ah, aux_ah, e_mq, aux_mq, vr = best_pack
        mq_d, _ = knn_country_probs(e_mq, mcq_cats, np.array([""] * len(mcq_cats)), ep_p, all_cats, all_ccs, all_creators)
        m_knn, _ = eval_ah66_isolated_mcq(ah_mcq_spec, mq_d)
        m_hyb, m_per = eval_ah66_isolated_mcq(ah_mcq_spec, mq_d, [{cc_vocab[j]: float(pr_v) for j, pr_v in enumerate(r)} for r in aux_mq], 0.35)
        ah_d, _ = knn_country_probs(e_ah, ah20_cats, np.array([""] * len(ah20_cats)), ep_p, all_cats, all_ccs, all_creators)
        print(f"  [{tag:20s}] Val20: Top1={vr['top1_pct']:5.2f}%, Top5={vr['top5_pct']:5.2f}% | MCQ kNN={m_knn} | kNN+Aux={m_hyb}", flush=True)
        return {"val20": vr, "mcq_knn": m_knn, "mcq_hyb": m_hyb}, m_per, {"knn": ah_d, "aux": aux_ah}

    del dino_model
    gc.collect()
    torch.cuda.empty_cache()

    results["C2_DINO_vit"], mcq_preds_all["C2_DINO_vit"], ah20_preds_all["C2_DINO_vit"] = run_dino_vit_arm("C2_DINO_vit", False, b2["best_state"])
    results["C3_DUAL_vit"], mcq_preds_all["C3_DUAL_vit"], ah20_preds_all["C3_DUAL_vit"] = run_dino_vit_arm("C3_DUAL_vit", True, b3["best_state"])

    # Export all ablation results + AH66 fusion payloads for zero-GPU local analysis on Mac!
    (args.output_dir / "ablation_summary.json").write_text(
        json.dumps({"gpu": torch.cuda.get_device_name(0), "elapsed_min": round((time.monotonic() - t0) / 60.0, 2), "cc_vocab": cc_vocab, "models": results}, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "ablation_mcq_preds.json").write_text(json.dumps(mcq_preds_all, indent=2), encoding="utf-8")
    # Save compact AH20 knn probs & aux arrays for full-scene fusion comparison across all 9 models!
    ah20_export = {}
    aux_npz = {}
    for k, pack in ah20_preds_all.items():
        ah20_export[k] = pack["knn"]
        if pack["aux"] is not None:
            aux_npz[k] = pack["aux"].astype(np.float16)
    (args.output_dir / "ablation_ah20_knn.json").write_text(json.dumps(ah20_export), encoding="utf-8")
    np.savez_compressed(args.output_dir / "ablation_ah20_aux.npz", **aux_npz)
    print(f"\nCompleted 3x3 Backbone Ablation in {(time.monotonic()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
