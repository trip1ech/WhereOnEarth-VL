"""GeoCueNet v2 Scaled L4 Worker (10,000 Creator-Disjoint Images x Pruned Top-14 Physical Cues):
  - Harvests Top-14 high-signal GeoGuessr physical cues across 2 fast GroundingDINO groups
    (bs=16, 4-stage sky/dashboard/NMS/sharpness hygiene) on:
      1) 10,000 globally balanced, creator-disjoint OSV-5M images (shards 00..74 -> ~55k crops)
      2) 66 `author_holdout_66` scenes + exact 127 isolated AH66 MCQ crops
      3) 300 locked `official_test_300` scenes (147 countries)
  - Pipelined per-shard extraction with rolling shard checkpoints (resumable!):
    extracts frozen uncropped `DINOv2-base` (exact 224x224, 1536-d) + GPU-bicubic `StreetCLIP`
    (336x336, 768-d) on the fly without storing 55k raw JPEGs in RAM!
  - Trains the ablation-winning `B3_DUAL_proj` recipe at 10k scale (3-seed ensemble, hidden=1024,
    Same-Category Multi-Scale Geo-Weighted SupCon) + 10k-scale `B1_SC_proj` & `B2_DINO_proj`
    references, using fast exact creator-masked GPU batched kNN!
"""
import argparse
import concurrent.futures
import gc
import hashlib
import inspect
import json
import math
import queue
import random
import re
import threading
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
)

from run_geocuenet_pilot import (
    DINO_ID,
    GDINO_ID,
    SEED,
    STREETCLIP_ID,
    box_iou,
    build_same_category_batches,
    clean_pil,
    crop_square_224,
    download_shard_images,
    eval_ah66_isolated_mcq,
    eval_per_category_val,
    laplacian_var,
    map_gdino_label_to_cat,
    same_category_geo_supcon_loss,
    set_seed,
)


def map_open_label_to_14(label: str) -> str:
    """Map open-ended labels from `base_8b_ah66_isolated_mcq.jsonl` to closest of Top-14 IDs."""
    s = label.lower()
    rules = [
        ("license_plate", r"plate|registration"),
        ("bollard", r"bollard|delineator|milestone|kilometer|km post|reflector post"),
        ("guardrail", r"guardrail|guard rail|barrier|railing"),
        ("road_marking", r"marking|centerline|center line|crosswalk|zebra|lane line|stripe|arrow on road"),
        ("curb_sidewalk", r"curb|kerb|sidewalk|pavement|cobblestone|paving"),
        ("utility_pole", r"utility pole|electric|power pole|telephone pole|telegraph|wooden pole|concrete pole|pole with wire"),
        ("streetlight", r"street\s?light|lamp\s?post|light pole|traffic light|signal light"),
        ("text_sign", r"text|shop|store|billboard|banner|cafe|restaurant|hotel|pharmacy|street name|house number|business|advertisement|poster"),
        ("road_sign", r"sign|stop|speed limit|yield|highway|route|direction|chevron|curve arrow"),
        ("vehicle", r"car|sedan|suv|truck|van|bus(?!\s*stop)|taxi|motorcycle|scooter|bike|tuk|pickup|vehicle"),
        ("building_roof", r"roof|building|house|facade|balcony|window|water tank|solar|architecture|cabin|shed|hut|temple|church|mosque|bus stop|bus shelter"),
        ("fence_wall", r"fence|wall|gate|hedge|stone wall|corrugated|mail\s?box|post\s?box|trash|garbage|bin|hydrant"),
        ("vegetation", r"tree|palm|cactus|banana|bush|plant|canopy|forest|pine|birch|eucalyptus|shrub|grass|hillside|flower"),
        ("soil_surface", r"soil|dirt|gravel|asphalt|road surface|sand|rock|mud|terrain|ground|beach"),
    ]
    for cid, pat in rules:
        if re.search(pat, s):
            return cid
    return "building_roof"


@torch.inference_mode()
def detect_14_cues_batch(gd_model, gd_proc, pil_imgs, groups, pp_kwarg_name: str, batch_size: int = 8):
    """Run 2 fast semantic prompt groups on `pil_imgs` with GroundingDINO-Tiny + 4-stage hygiene.
    Returns list-of-lists of dicts containing raw PIL `crop_im` (224x224) to skip JPEG round-trip!
    """
    n = len(pil_imgs)
    per_img_cands = [[] for _ in range(n)]
    top_sky_allowed = {"utility_pole", "streetlight", "building_roof", "vegetation"}
    bot_dash_allowed = {"road_marking", "curb_sidewalk", "soil_surface"}

    for grp in groups:
        cats = grp["categories"]
        prompt_str = " ".join(c["prompt"].lower().rstrip(".") + "." for c in cats)
        for s in range(0, n, batch_size):
            b_imgs = pil_imgs[s:s + batch_size]
            b_texts = [prompt_str] * len(b_imgs)
            inputs = gd_proc(images=b_imgs, text=b_texts, padding=True, return_tensors="pt").to("cuda")
            with torch.amp.autocast("cuda", dtype=torch.float16):
                outputs = gd_model(**inputs)
            target_sizes = [(im.size[1], im.size[0]) for im in b_imgs]
            pp_kwargs = {pp_kwarg_name: 0.25, "text_threshold": 0.22, "target_sizes": target_sizes}
            results = gd_proc.post_process_grounded_object_detection(outputs, inputs.input_ids, **pp_kwargs)
            for bi, res in enumerate(results):
                im = b_imgs[bi]
                w, h = im.size
                raw_labels = res.get("text_labels") if "text_labels" in res else res["labels"]
                boxes = res["boxes"].detach().cpu().tolist()
                scores = res["scores"].detach().cpu().tolist()
                for bb, sc, rlbl in zip(boxes, scores, raw_labels):
                    cat = map_gdino_label_to_cat(rlbl, cats)
                    if cat is None:
                        continue
                    x1, y1, x2, y2 = max(0.0, bb[0]), max(0.0, bb[1]), min(float(w), bb[2]), min(float(h), bb[3])
                    bw, bh = x2 - x1, y2 - y1
                    if bw < 14.0 or bh < 14.0:
                        continue
                    area_frac = (bw * bh) / max(1.0, float(w * h))
                    if area_frac < cat.get("min_area", 0.002) or area_frac > cat.get("max_area", 0.42):
                        continue
                    if max(bw / bh, bh / bw) > 12.0:
                        continue
                    xc = ((x1 + x2) / 2.0) / w
                    yc = ((y1 + y2) / 2.0) / h
                    if yc < 0.20 and cat["id"] not in top_sky_allowed:
                        continue
                    if (y1 / h) > 0.78 and 0.15 < xc < 0.85 and cat["id"] not in bot_dash_allowed:
                        continue
                    per_img_cands[s + bi].append({
                        "cat_id": cat["id"],
                        "score": float(sc),
                        "box_px": [x1, y1, x2, y2],
                        "bbox_1000": [round(1000 * x1 / w, 1), round(1000 * y1 / h, 1), round(1000 * x2 / w, 1), round(1000 * y2 / h, 1)],
                        "area_frac": round(area_frac, 4),
                    })

    cleaned = []
    for idx, cands in enumerate(per_img_cands):
        im = pil_imgs[idx]
        cands.sort(key=lambda x: -x["score"])
        kept = []
        cat_count = Counter()
        for max_per_cat in (1, 2):
            for c in cands:
                if len(kept) >= 6:
                    break
                if c.get("_used"):
                    continue
                if cat_count[c["cat_id"]] >= max_per_cat:
                    continue
                if any(box_iou(c["bbox_1000"], k["bbox_1000"]) > 0.55 for k in kept if k["cat_id"] == c["cat_id"]):
                    continue
                crop_im = crop_square_224(im, c["box_px"], pad_frac=0.08)
                sharp = laplacian_var(crop_im)
                if sharp < 25.0:
                    continue
                c["_used"] = True
                cat_count[c["cat_id"]] += 1
                kept.append({
                    "cat_id": c["cat_id"],
                    "score": round(c["score"], 4),
                    "bbox_1000": c["bbox_1000"],
                    "area_frac": c["area_frac"],
                    "sharpness": round(sharp, 1),
                    "pil": crop_im,
                })
        cleaned.append(kept)
    return cleaned


@torch.inference_mode()
def extract_uncropped_dual_gpu(
    dino_model,
    dino_mean,
    dino_std,
    sc_model,
    sc_mean,
    sc_std,
    sc_size: int,
    pil_list,
    batch_size: int = 128,
):
    """Extract frozen uncropped DINOv2-base (exact 224x224 -> 1536-d) + GPU-bicubic StreetCLIP
    (224->336 on CUDA -> 768-d) directly from 224x224 PIL crops! Zero HF center-crop loss!
    """
    if not pil_list:
        return np.zeros((0, 1536), dtype=np.float16), np.zeros((0, 768), dtype=np.float16)
    d_chunks, s_chunks = [], []
    for s in range(0, len(pil_list), batch_size):
        b = pil_list[s:s + batch_size]
        arr = np.stack([np.asarray(im, dtype=np.uint8) for im in b], axis=0)
        t224 = torch.from_numpy(arr).permute(0, 3, 1, 2).to("cuda", non_blocking=True).float() / 255.0
        # 1) DINOv2-base (EXACT uncropped 224x224)
        pix_d = (t224 - dino_mean) / dino_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = dino_model(pixel_values=pix_d).last_hidden_state
            c = F.normalize(out[:, 0, :].float(), dim=-1)
            m = F.normalize(out[:, 1:, :].mean(dim=1).float(), dim=-1)
            df = F.normalize(torch.cat([c, m], dim=-1), dim=-1)
        d_chunks.append(df.cpu().numpy().astype(np.float16))
        # 2) StreetCLIP ViT-L/14 (GPU bicubic 224 -> sc_size, clamped to [0, 1])
        if sc_size != 224:
            t_sc = F.interpolate(t224, size=(sc_size, sc_size), mode="bicubic", align_corners=False, antialias=True).clamp(0.0, 1.0)
        else:
            t_sc = t224
        pix_s = (t_sc - sc_mean) / sc_std
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            sf = sc_model.get_image_features(pixel_values=pix_s)
            if not isinstance(sf, torch.Tensor):
                sf = sf.pooler_output if hasattr(sf, "pooler_output") else sf[0]
            sf = F.normalize(sf.float(), dim=-1)
        s_chunks.append(sf.cpu().numpy().astype(np.float16))
    return np.concatenate(d_chunks, axis=0), np.concatenate(s_chunks, axis=0)


class GeoCueProjectorV2(nn.Module):
    """Scaled Category-Conditioned Residual + FiLM GeoProjector (hidden=1024 for 55k+ crops)."""

    def __init__(self, in_dim: int = 2304, hidden_dim: int = 1024, out_dim: int = 512, n_cats: int = 14, n_countries: int = 210, dropout: float = 0.25):
        super().__init__()
        self.cat_emb = nn.Embedding(n_cats, 64)
        self.in_norm = nn.LayerNorm(in_dim)
        self.base_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.res_mlp = nn.Sequential(
            nn.Linear(in_dim + 64, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )
        nn.init.zeros_(self.res_mlp[-1].weight)
        nn.init.zeros_(self.res_mlp[-1].bias)
        self.film_gamma = nn.Linear(64, out_dim)
        self.film_beta = nn.Linear(64, out_dim)
        nn.init.zeros_(self.film_gamma.weight)
        nn.init.zeros_(self.film_gamma.bias)
        nn.init.zeros_(self.film_beta.weight)
        nn.init.zeros_(self.film_beta.bias)
        self.log_scale = nn.Parameter(torch.tensor(math.log(16.0)))
        self.country_head = nn.Sequential(
            nn.LayerNorm(out_dim),
            nn.Dropout(dropout),
            nn.Linear(out_dim, n_countries),
        )

    def forward(self, x, cat_idx):
        xn = self.in_norm(x)
        ce = self.cat_emb(cat_idx)
        h = self.base_proj(xn) + self.res_mlp(torch.cat([xn, ce], dim=-1))
        h = h * (1.0 + 0.25 * torch.tanh(self.film_gamma(ce))) + 0.25 * self.film_beta(ce)
        emb = F.normalize(h, dim=-1)
        cc_logits = self.country_head(emb)
        return emb, cc_logits, self.log_scale.exp().clamp(5.0, 45.0)


@torch.inference_mode()
def knn_country_probs_gpu(
    q_embs: np.ndarray,
    q_cats: np.ndarray,
    q_cr_ids,
    g_embs: np.ndarray,
    g_cats: np.ndarray,
    g_cc_ids: np.ndarray,
    g_cr_ids: np.ndarray,
    cc_vocab: list,
    tau: float = 0.07,
    topk: int = 45,
    return_top_matches: bool = False,
):
    """Exact creator-masked same-category cosine kNN on CUDA (~50x faster than CPU!)."""
    n_q = len(q_embs)
    out_dists = [None] * n_q
    out_matches = [None] * n_q if return_top_matches else None

    g_by_cat = defaultdict(list)
    for i, c in enumerate(g_cats):
        g_by_cat[int(c)].append(i)
    q_by_cat = defaultdict(list)
    for i, c in enumerate(q_cats):
        q_by_cat[int(c)].append(i)

    for cid, q_idx_list in q_by_cat.items():
        q_idx = np.array(q_idx_list, dtype=np.int64)
        g_idx = np.array(g_by_cat.get(cid, []), dtype=np.int64)
        if len(g_idx) < 5:
            g_idx = np.arange(len(g_embs), dtype=np.int64)
        G_t = torch.from_numpy(g_embs[g_idx].astype(np.float32)).to("cuda")
        g_cr_t = torch.from_numpy(g_cr_ids[g_idx]).to("cuda") if q_cr_ids is not None else None
        g_cc_local = g_cc_ids[g_idx]

        for s in range(0, len(q_idx), 512):
            sub_q = q_idx[s:s + 512]
            Q_t = torch.from_numpy(q_embs[sub_q].astype(np.float32)).to("cuda")
            sims = Q_t @ G_t.T  # [B, Ng]
            if q_cr_ids is not None:
                q_cr_t = torch.from_numpy(q_cr_ids[sub_q]).to("cuda")
                same_cr = (q_cr_t[:, None] == g_cr_t[None, :]) & (q_cr_t[:, None] >= 0)
                sims = sims.masked_fill(same_cr, -1e9)
            k = min(topk, sims.shape[1])
            top_v, top_i = torch.topk(sims, k=k, dim=1)
            # Filter out any masked (-1e9) entries cleanly
            valid_m = top_v > -1e5
            max_v = top_v[:, :1]
            w = torch.exp(((top_v - max_v) / tau).clamp(min=-50.0, max=0.0)) * valid_m.float()
            w = w / w.sum(dim=1, keepdim=True).clamp(min=1e-9)

            top_i_np = top_i.cpu().numpy()
            top_v_np = top_v.cpu().numpy()
            w_np = w.cpu().numpy()
            for bi, orig_qi in enumerate(sub_q):
                cc_mass = defaultdict(float)
                for j in range(k):
                    wv = float(w_np[bi, j])
                    if wv <= 0.0:
                        continue
                    cc_name = cc_vocab[int(g_cc_local[top_i_np[bi, j]])]
                    cc_mass[cc_name] += wv
                out_dists[int(orig_qi)] = dict(cc_mass)
                if return_top_matches:
                    out_matches[int(orig_qi)] = [
                        (int(g_idx[top_i_np[bi, j]]), round(float(top_v_np[bi, j]), 4), cc_vocab[int(g_cc_local[top_i_np[bi, j]])])
                        for j in range(min(3, k))
                        if float(w_np[bi, j]) > 0.0
                    ]
    return out_dists, out_matches


def train_single_projector(
    tag: str,
    x_p_np: np.ndarray,
    tr_idx,
    va_idx,
    tr_meta,
    va_meta,
    tr_cats,
    va_cats,
    all_cats,
    tr_cr_ids,
    va_cr_ids,
    tr_cc_ids,
    cc_vocab,
    cc_to_id,
    cat_id_list,
    epochs: int = 40,
    seed: int = SEED,
    hidden_dim: int = 1024,
):
    set_seed(seed)
    t_tr = time.monotonic()
    in_dim = x_p_np.shape[1]
    x_tr = torch.from_numpy(x_p_np[tr_idx].astype(np.float32)).to("cuda")
    c_tr = torch.tensor(tr_cats, dtype=torch.long, device="cuda")
    cc_tr = torch.tensor(tr_cc_ids, dtype=torch.long, device="cuda")
    cr_tr = torch.tensor(tr_cr_ids, dtype=torch.long, device="cuda")
    lat_tr = torch.tensor([math.radians(m["latitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")
    lon_tr = torch.tensor([math.radians(m["longitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")

    proj = GeoCueProjectorV2(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=512,
        n_cats=len(cat_id_list),
        n_countries=len(cc_vocab),
        dropout=0.25,
    ).to("cuda")
    opt = torch.optim.AdamW(proj.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    rng = random.Random(seed)

    def encode_np(arr_np, cats_np):
        proj.eval()
        el, al = [], []
        with torch.inference_mode():
            for s in range(0, len(arr_np), 2048):
                xb = torch.from_numpy(arr_np[s:s + 2048].astype(np.float32)).to("cuda")
                cb = torch.tensor(cats_np[s:s + 2048], dtype=torch.long, device="cuda")
                e, ccl, _ = proj(xb, cb)
                el.append(e.cpu().numpy().astype(np.float32))
                al.append(F.softmax(ccl.float(), dim=-1).cpu().numpy().astype(np.float32))
        return np.concatenate(el, axis=0), np.concatenate(al, axis=0)

    best_state, best_score, best_vr = None, -1.0, None
    for ep in range(1, epochs + 1):
        proj.train()
        for b in build_same_category_batches(tr_cats, batch_size=384, cats_per_batch=4, rng=rng):
            bi = torch.tensor(b, dtype=torch.long, device="cuda")
            opt.zero_grad(set_to_none=True)
            emb, cc_log, sc = proj(x_tr[bi], c_tr[bi])
            loss, _, _ = same_category_geo_supcon_loss(emb, cc_log, c_tr[bi], cc_tr[bi], cr_tr[bi], lat_tr[bi], lon_tr[bi], sc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
        sched.step()
        if ep in (10, 20, 30, epochs):
            e_all, _ = encode_np(x_p_np, all_cats)
            vd, _ = knn_country_probs_gpu(
                e_all[va_idx], va_cats, va_cr_ids, e_all[tr_idx], tr_cats, tr_cc_ids, tr_cr_ids, cc_vocab, tau=0.07, topk=45
            )
            vr = eval_per_category_val(va_meta, vd, cat_id_list)
            score = vr["top1_pct"] + 0.35 * vr["top5_pct"]
            if score > best_score:
                best_score = score
                best_vr = vr
                best_state = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}

    proj.load_state_dict(best_state)
    print(f"  [{tag:18s}] Val14 BEST: Top1={best_vr['top1_pct']:5.2f}%, Top5={best_vr['top5_pct']:5.2f}% ({time.monotonic()-t_tr:.1f}s)", flush=True)
    return proj, best_state, best_vr, encode_np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--epochs", type=int, default=40)
    args = parser.parse_args()

    set_seed(SEED)
    t0 = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.output_dir / "tmp"
    ckpt_dir = args.output_dir / "ckpt_shards"
    tmp_dir.mkdir(exist_ok=True)
    ckpt_dir.mkdir(exist_ok=True)

    tax = json.loads((args.input_dir / "geoguessr_cue_taxonomy_v2_14.json").read_text(encoding="utf-8"))
    groups = tax["detector_groups"]
    cat_id_list = [c["id"] for g in groups for c in g["categories"]]
    cat_to_idx = {cid: i for i, cid in enumerate(cat_id_list)}
    gd_bs = 16 if torch.cuda.get_device_properties(0).total_memory > 35e9 else 8
    ext_bs = 256 if torch.cuda.get_device_properties(0).total_memory > 35e9 else 128
    print(f"Loaded GeoCueNet v2 Top-{len(cat_id_list)} Taxonomy across {len(groups)} fast groups on {torch.cuda.get_device_name(0)} (gd_bs={gd_bs}, ext_bs={ext_bs}).", flush=True)

    manifest = [json.loads(l) for l in (args.input_dir / "v2_manifest_10k.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ah_rows = [json.loads(l) for l in (args.input_dir / "author_holdout_multiscale.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    t300_rows = [json.loads(l) for l in (args.input_dir / "official_test_300_multiscale.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ah_mcq_spec = [json.loads(l) for l in (args.input_dir / "base_8b_ah66_isolated_mcq.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # =========================================================================
    # STAGE 1: Load GroundingDINO-Tiny + Frozen DINOv2-base + Frozen StreetCLIP
    # =========================================================================
    print("\n=== Stage 1: Loading 3 Vision Models (~2.8 GB VRAM on L4) ===", flush=True)
    gd_proc = AutoProcessor.from_pretrained(GDINO_ID)
    if hasattr(gd_proc, "image_processor") and hasattr(gd_proc.image_processor, "size"):
        gd_proc.image_processor.size = {"shortest_edge": 640, "longest_edge": 800}
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to("cuda").eval()
    pp_sig = inspect.signature(gd_proc.post_process_grounded_object_detection)
    pp_kwarg_name = "threshold" if "threshold" in pp_sig.parameters else "box_threshold"

    dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)
    dino_mean = torch.tensor(dino_proc.image_mean, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
    dino_std = torch.tensor(dino_proc.image_std, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
    dino_model = AutoModel.from_pretrained(DINO_ID).to("cuda").eval()

    sc_proc = CLIPProcessor.from_pretrained(STREETCLIP_ID)
    sc_ip = sc_proc.image_processor
    sc_mean = torch.tensor(sc_ip.image_mean, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
    sc_std = torch.tensor(sc_ip.image_std, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
    sc_size = sc_ip.crop_size["height"] if isinstance(sc_ip.crop_size, dict) else int(sc_ip.crop_size)
    sc_model = CLIPModel.from_pretrained(STREETCLIP_ID).to("cuda").eval()
    print(f"  All 3 models loaded (StreetCLIP size={sc_size}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    # =========================================================================
    # STAGE 2: Harvest & Extract AH66 (66 + 127 MCQ) AND Locked official_test_300 (300)
    # =========================================================================
    eval_cache = ckpt_dir / "eval_sets_dual.npz"
    if eval_cache.exists() and (ckpt_dir / "ah14_meta.jsonl").exists() and (ckpt_dir / "t300_meta.jsonl").exists():
        print("=== Stage 2: Loaded cached AH66 + test300 14-cue dual embeddings ===", flush=True)
        ah14_meta = [json.loads(l) for l in (ckpt_dir / "ah14_meta.jsonl").read_text().splitlines() if l.strip()]
        t300_meta = [json.loads(l) for l in (ckpt_dir / "t300_meta.jsonl").read_text().splitlines() if l.strip()]
        mcq_meta = [json.loads(l) for l in (ckpt_dir / "mcq_meta.jsonl").read_text().splitlines() if l.strip()]
        ec = np.load(eval_cache)
        ah14_dino, ah14_sc = ec["ah14_dino"], ec["ah14_sc"]
        t300_dino, t300_sc = ec["t300_dino"], ec["t300_sc"]
        mcq_dino, mcq_sc = ec["mcq_dino"], ec["mcq_sc"]
    else:
        print("\n=== Stage 2: Harvesting 14-Cue Crops + Uncropped Dual Features on AH66 & official_test_300 ===", flush=True)
        ah_pils = []
        ah_by_id = {}
        with zipfile.ZipFile(args.input_dir / "author-holdout-eval.zip") as z:
            for r in ah_rows:
                payload = z.read(r["image"])
                if hashlib.sha256(payload).hexdigest() != r["sha256"]:
                    raise ValueError(f"AH66 SHA mismatch: {r['id']}")
                im = clean_pil(payload, max_edge=768)
                ah_pils.append(im)
                ah_by_id[r["id"]] = im

        ah_crops_list = detect_14_cues_batch(gd_model, gd_proc, ah_pils, groups, pp_kwarg_name, batch_size=gd_bs)
        ah14_meta, ah14_pils = [], []
        for r, crops in zip(ah_rows, ah_crops_list):
            for ci, c in enumerate(crops):
                ah14_meta.append({
                    "id": r["id"], "country": r["country"], "crop_idx": ci,
                    "cat_id": c["cat_id"], "cat_idx": cat_to_idx[c["cat_id"]],
                    "score": c["score"], "bbox_1000": c["bbox_1000"], "area_frac": c["area_frac"],
                })
                ah14_pils.append(c["pil"])
        ah14_dino, ah14_sc = extract_uncropped_dual_gpu(dino_model, dino_mean, dino_std, sc_model, sc_mean, sc_std, sc_size, ah14_pils, batch_size=ext_bs)

        mcq_meta, mcq_pils = [], []
        for item in ah_mcq_spec:
            im = ah_by_id[item["id"]]
            w, h = im.size
            b = item["bbox_1000"]
            cid = map_open_label_to_14(item["label"])
            mcq_meta.append({"id": item["id"], "crop_idx": item["crop_idx"], "cat_id": cid, "cat_idx": cat_to_idx[cid], "is_text_like": item["is_text_like"]})
            mcq_pils.append(crop_square_224(im, [b[0]/1000*w, b[1]/1000*h, b[2]/1000*w, b[3]/1000*h], pad_frac=0.08))
        mcq_dino, mcq_sc = extract_uncropped_dual_gpu(dino_model, dino_mean, dino_std, sc_model, sc_mean, sc_std, sc_size, mcq_pils, batch_size=ext_bs)

        t300_pils = []
        with zipfile.ZipFile(args.input_dir / "official-test-300.zip") as z:
            for r in t300_rows:
                payload = z.read(r["image"])
                if hashlib.sha256(payload).hexdigest() != r["sha256"]:
                    raise ValueError(f"test300 SHA mismatch: {r['id']}")
                t300_pils.append(clean_pil(payload, max_edge=768))

        t300_crops_list = detect_14_cues_batch(gd_model, gd_proc, t300_pils, groups, pp_kwarg_name, batch_size=gd_bs)
        t300_meta, t300_crop_pils = [], []
        for r, crops in zip(t300_rows, t300_crops_list):
            for ci, c in enumerate(crops):
                t300_meta.append({
                    "id": r["id"], "country": r["country"], "crop_idx": ci,
                    "cat_id": c["cat_id"], "cat_idx": cat_to_idx[c["cat_id"]],
                    "score": c["score"], "bbox_1000": c["bbox_1000"], "area_frac": c["area_frac"],
                })
                t300_crop_pils.append(c["pil"])
        t300_dino, t300_sc = extract_uncropped_dual_gpu(dino_model, dino_mean, dino_std, sc_model, sc_mean, sc_std, sc_size, t300_crop_pils, batch_size=ext_bs)

        (ckpt_dir / "ah14_meta.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ah14_meta), encoding="utf-8")
        (ckpt_dir / "t300_meta.jsonl").write_text("".join(json.dumps(x) + "\n" for x in t300_meta), encoding="utf-8")
        (ckpt_dir / "mcq_meta.jsonl").write_text("".join(json.dumps(x) + "\n" for x in mcq_meta), encoding="utf-8")
        np.savez(eval_cache, ah14_dino=ah14_dino, ah14_sc=ah14_sc, t300_dino=t300_dino, t300_sc=t300_sc, mcq_dino=mcq_dino, mcq_sc=mcq_sc)
        print(
            f"  AH66: {len(ah14_meta)} crops across {len({x['id'] for x in ah14_meta})}/66 imgs | "
            f"MCQ: {len(mcq_meta)} crops | "
            f"official_test_300: {len(t300_meta)} crops across {len({x['id'] for x in t300_meta})}/300 imgs!",
            flush=True,
        )
        del ah_pils, ah_by_id, ah14_pils, mcq_pils, t300_pils, t300_crop_pils
        gc.collect()

    # =========================================================================
    # STAGE 3: Pipelined 10,000-Image Harvest + Dual Feature Extraction (75 Shards, Checkpointed!)
    # =========================================================================
    print(f"\n=== Stage 3: Streaming {len(manifest)} Images Across Shards (2-Worker Parallel DL + Checkpointed GPU) ===", flush=True)
    by_slot = defaultdict(list)
    for r in manifest:
        by_slot[int(r["slot"])].append(r)
    slots = sorted(by_slot.keys())
    todo_slots = [sl for sl in slots if not ((ckpt_dir / f"shard_{sl:02d}.npz").exists() and (ckpt_dir / f"shard_{sl:02d}.jsonl").exists())]
    print(f"  Total shards={len(slots)}, already checkpointed={len(slots)-len(todo_slots)}, remaining={len(todo_slots)}", flush=True)

    t_h = time.monotonic()
    if todo_slots:
        q_shards = queue.Queue(maxsize=4)
        dl_err = []

        def dl_producer():
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fut_map = {}
                    it = iter(todo_slots)
                    for _ in range(min(3, len(todo_slots))):
                        sl = next(it)
                        fut_map[sl] = pool.submit(download_shard_images, sl, by_slot[sl], tmp_dir)
                    for sl in todo_slots:
                        res_item = fut_map.pop(sl).result()
                        q_shards.put(res_item)
                        try:
                            nxt = next(it)
                            fut_map[nxt] = pool.submit(download_shard_images, nxt, by_slot[nxt], tmp_dir)
                        except StopIteration:
                            pass
            except Exception as e:
                dl_err.append(e)
            finally:
                q_shards.put(None)

        th = threading.Thread(target=dl_producer, daemon=True)
        th.start()
        done_cnt, done_imgs, done_crops = 0, 0, 0
        while True:
            item = q_shards.get()
            if item is None:
                break
            sl, s_rows, s_imgs = item
            crops_per_img = detect_14_cues_batch(gd_model, gd_proc, s_imgs, groups, pp_kwarg_name, batch_size=gd_bs)
            sh_meta, sh_pils = [], []
            for r, crops in zip(s_rows, crops_per_img):
                attr = str(r.get("attribution") or ("anon_" + r["id"])).strip().lower()
                for ci, c in enumerate(crops):
                    sh_meta.append({
                        "id": r["id"], "country": r["country"], "latitude": float(r["latitude"]),
                        "longitude": float(r["longitude"]), "attribution": attr, "split": r["split"],
                        "cat_id": c["cat_id"], "cat_idx": cat_to_idx[c["cat_id"]],
                        "score": c["score"], "bbox_1000": c["bbox_1000"], "area_frac": c["area_frac"],
                    })
                    sh_pils.append(c["pil"])
            sh_dino, sh_sc = extract_uncropped_dual_gpu(dino_model, dino_mean, dino_std, sc_model, sc_mean, sc_std, sc_size, sh_pils, batch_size=ext_bs)
            np.savez(ckpt_dir / f"shard_{sl:02d}.npz", dino=sh_dino, sc=sh_sc)
            (ckpt_dir / f"shard_{sl:02d}.jsonl").write_text("".join(json.dumps(x) + "\n" for x in sh_meta), encoding="utf-8")
            done_cnt += 1
            done_imgs += len(s_rows)
            done_crops += len(sh_meta)
            if done_cnt % 10 == 0 or done_cnt == len(todo_slots):
                print(
                    f"  [Harvest+Dual] shard {sl:02d} ({done_cnt}/{len(todo_slots)}) | "
                    f"imgs={done_imgs} | crops={done_crops} | elapsed={(time.monotonic()-t_h)/60:.1f}m",
                    flush=True,
                )
        th.join()
        if dl_err:
            raise dl_err[0]

    # Free all 3 vision encoders before Stage 4 projector training!
    del gd_model, gd_proc, dino_model, sc_model
    gc.collect()
    torch.cuda.empty_cache()

    # Load all checkpointed shards into unified memory-efficient arrays
    bank_meta, dino_parts, sc_parts = [], [], []
    for sl in slots:
        lines = [json.loads(l) for l in (ckpt_dir / f"shard_{sl:02d}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        bank_meta.extend(lines)
        z = np.load(ckpt_dir / f"shard_{sl:02d}.npz")
        dino_parts.append(z["dino"])
        sc_parts.append(z["sc"])
    p_dino = np.concatenate(dino_parts, axis=0)
    p_sc = np.concatenate(sc_parts, axis=0)
    del dino_parts, sc_parts
    gc.collect()

    cat_counts = Counter(m["cat_id"] for m in bank_meta)
    print(
        f"\nLoaded unified 10k 14-Cue Bank: {len(bank_meta)} clean crops | "
        f"DINO={p_dino.shape}, SC={p_sc.shape} | total elapsed={(time.monotonic()-t0)/60:.1f}m",
        flush=True,
    )
    print(f"  14-category counts: {dict(cat_counts.most_common())}", flush=True)

    # Build fast integer vocabularies & indices
    tr_idx = np.array([i for i, m in enumerate(bank_meta) if m["split"] == "train"], dtype=np.int64)
    va_idx = np.array([i for i, m in enumerate(bank_meta) if m["split"] == "val"], dtype=np.int64)
    tr_meta = [bank_meta[i] for i in tr_idx]
    va_meta = [bank_meta[i] for i in va_idx]

    all_cats = np.array([m["cat_idx"] for m in bank_meta], dtype=np.int64)
    tr_cats = all_cats[tr_idx]
    va_cats = all_cats[va_idx]
    ah14_cats = np.array([m["cat_idx"] for m in ah14_meta], dtype=np.int64)
    t300_cats = np.array([m["cat_idx"] for m in t300_meta], dtype=np.int64)
    mcq_cats = np.array([m["cat_idx"] for m in mcq_meta], dtype=np.int64)

    cc_vocab = sorted({m["country"] for m in bank_meta})
    cc_to_id = {c: i for i, c in enumerate(cc_vocab)}
    cr_vocab = sorted({m["attribution"] for m in bank_meta})
    cr_to_id = {c: i for i, c in enumerate(cr_vocab)}

    all_cc_ids = np.array([cc_to_id[m["country"]] for m in bank_meta], dtype=np.int64)
    tr_cc_ids = all_cc_ids[tr_idx]
    all_cr_ids = np.array([cr_to_id[m["attribution"]] for m in bank_meta], dtype=np.int64)
    tr_cr_ids = all_cr_ids[tr_idx]
    va_cr_ids = all_cr_ids[va_idx]

    def norm_cat(d_a, s_a):
        x = np.concatenate([d_a.astype(np.float32), s_a.astype(np.float32)], axis=-1)
        x /= np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))
        return x

    # =========================================================================
    # STAGE 4: Frozen Baselines + 10k-Scale B1/B2 + Champion 3-Seed B3_DUAL_ens3!
    # =========================================================================
    print("\n=== Stage 4: Frozen Baselines + 10k GeoCueNet v2 Training (GPU Batched kNN!) ===", flush=True)
    results = {}
    mcq_preds_all = {}
    ah14_knn_all, ah14_aux_all = {}, {}
    t300_knn_all, t300_aux_all = {}, {}
    t300_matches_best = None

    # 4A. Frozen kNN references on 55k bank
    for tag, xp, xah, xt3, xmq in [
        ("A_SC_frozen_10k", p_sc.astype(np.float32), ah14_sc.astype(np.float32), t300_sc.astype(np.float32), mcq_sc.astype(np.float32)),
        ("A_DINO_frozen_10k", p_dino.astype(np.float32), ah14_dino.astype(np.float32), t300_dino.astype(np.float32), mcq_dino.astype(np.float32)),
        ("A_DUAL_frozen_10k", norm_cat(p_dino, p_sc), norm_cat(ah14_dino, ah14_sc), norm_cat(t300_dino, t300_sc), norm_cat(mcq_dino, mcq_sc)),
    ]:
        vd, _ = knn_country_probs_gpu(xp[va_idx], va_cats, va_cr_ids, xp[tr_idx], tr_cats, tr_cc_ids, tr_cr_ids, cc_vocab, topk=45)
        vr = eval_per_category_val(va_meta, vd, cat_id_list)
        md, _ = knn_country_probs_gpu(xmq, mcq_cats, None, xp, all_cats, all_cc_ids, all_cr_ids, cc_vocab, topk=45)
        mr, mper = eval_ah66_isolated_mcq(ah_mcq_spec, md)
        ah_d, _ = knn_country_probs_gpu(xah, ah14_cats, None, xp, all_cats, all_cc_ids, all_cr_ids, cc_vocab, topk=45)
        t3_d, _ = knn_country_probs_gpu(xt3, t300_cats, None, xp, all_cats, all_cc_ids, all_cr_ids, cc_vocab, topk=45)
        results[tag] = {"val14": vr, "mcq_knn": mr}
        mcq_preds_all[tag] = mper
        ah14_knn_all[tag] = ah_d
        t300_knn_all[tag] = t3_d
        print(f"  [{tag:18s}] Val14: Top1={vr['top1_pct']:5.2f}%, Top5={vr['top5_pct']:5.2f}% | MCQ kNN={mr}", flush=True)

    # 4B. 10k-Scale Single-Backbone References (B1_SC_proj_10k, B2_DINO_proj_10k)
    common_tr = (tr_idx, va_idx, tr_meta, va_meta, tr_cats, va_cats, all_cats, tr_cr_ids, va_cr_ids, tr_cc_ids, cc_vocab, cc_to_id, cat_id_list, args.epochs)
    for tag, xp, xah, xt3, xmq in [
        ("B1_SC_proj_10k", p_sc, ah14_sc, t300_sc, mcq_sc),
        ("B2_DINO_proj_10k", p_dino, ah14_dino, t300_dino, mcq_dino),
    ]:
        _, _, vr, enc = train_single_projector(tag, xp, *common_tr, seed=SEED, hidden_dim=1024)
        ep, _ = enc(xp, all_cats)
        eah, aah = enc(xah, ah14_cats)
        et3, at3 = enc(xt3, t300_cats)
        emq, amq = enc(xmq, mcq_cats)
        md, _ = knn_country_probs_gpu(emq, mcq_cats, None, ep, all_cats, all_cc_ids, all_cr_ids, cc_vocab, topk=45)
        m_knn, _ = eval_ah66_isolated_mcq(ah_mcq_spec, md)
        m_hyb, m_per = eval_ah66_isolated_mcq(ah_mcq_spec, md, [{cc_vocab[j]: float(pr) for j, pr in enumerate(r)} for r in amq], 0.35)
        ah_d, _ = knn_country_probs_gpu(eah, ah14_cats, None, ep, all_cats, all_cc_ids, all_cr_ids, cc_vocab, topk=45)
        t3_d, _ = knn_country_probs_gpu(et3, t300_cats, None, ep, all_cats, all_cc_ids, all_cr_ids, cc_vocab, topk=45)
        results[tag] = {"val14": vr, "mcq_knn": m_knn, "mcq_hyb": m_hyb}
        mcq_preds_all[tag] = m_per
        ah14_knn_all[tag], ah14_aux_all[tag] = ah_d, aah.astype(np.float16)
        t300_knn_all[tag], t300_aux_all[tag] = t3_d, at3.astype(np.float16)
        print(f"    -> {tag} MCQ kNN={m_knn} | kNN+Aux={m_hyb}", flush=True)

    # 4C. CHAMPION: 3-Seed Frozen Uncropped Dual GeoCueProjectorV2 Ensemble (B3_DUAL_ens3_10k)!
    print("\n  -> Training Champion 3-Seed Dual Ensemble (B3_DUAL_ens3_10k, hidden=1024)...", flush=True)
    x_p_dual = np.concatenate([p_dino, p_sc], axis=-1)
    x_ah_dual = np.concatenate([ah14_dino, ah14_sc], axis=-1)
    x_t3_dual = np.concatenate([t300_dino, t300_sc], axis=-1)
    x_mq_dual = np.concatenate([mcq_dino, mcq_sc], axis=-1)

    ens_states = []
    ep_list, eah_list, et3_list, emq_list = [], [], [], []
    aah_sum, at3_sum, amq_sum = None, None, None

    for si, sd in enumerate((SEED, SEED + 101, SEED + 202)):
        tag_s = f"B3_DUAL_s{si}"
        _, st, vr_s, enc = train_single_projector(tag_s, x_p_dual, *common_tr, seed=sd, hidden_dim=1024)
        ens_states.append(st)
        ep, _ = enc(x_p_dual, all_cats)
        eah, aah = enc(x_ah_dual, ah14_cats)
        et3, at3 = enc(x_t3_dual, t300_cats)
        emq, amq = enc(x_mq_dual, mcq_cats)
        ep_list.append(ep)
        eah_list.append(eah)
        et3_list.append(et3)
        emq_list.append(emq)
        aah_sum = aah if aah_sum is None else (aah_sum + aah)
        at3_sum = at3 if at3_sum is None else (at3_sum + at3)
        amq_sum = amq if amq_sum is None else (amq_sum + amq)
        if si == 0:
            # Also log single-seed B3_DUAL_s0 for direct comparison with 3-seed ensemble
            md0, _ = knn_country_probs_gpu(emq, mcq_cats, None, ep, all_cats, all_cc_ids, all_cr_ids, cc_vocab, topk=45)
            m0_knn, _ = eval_ah66_isolated_mcq(ah_mcq_spec, md0)
            m0_hyb, m0_per = eval_ah66_isolated_mcq(ah_mcq_spec, md0, [{cc_vocab[j]: float(pr) for j, pr in enumerate(r)} for r in amq], 0.35)
            results["B3_DUAL_s0_10k"] = {"val14": vr_s, "mcq_knn": m0_knn, "mcq_hyb": m0_hyb}
            mcq_preds_all["B3_DUAL_s0_10k"] = m0_per
            print(f"    -> B3_DUAL_s0_10k MCQ kNN={m0_knn} | kNN+Aux={m0_hyb}", flush=True)

    # Concatenate & L2-normalize 3-seed embeddings -> 1536-d ensemble geo sphere!
    def cat_norm(lst):
        x = np.concatenate(lst, axis=-1)
        x /= np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))
        return x

    ep_ens = cat_norm(ep_list)
    eah_ens = cat_norm(eah_list)
    et3_ens = cat_norm(et3_list)
    emq_ens = cat_norm(emq_list)
    aah_ens = (aah_sum / 3.0).astype(np.float32)
    at3_ens = (at3_sum / 3.0).astype(np.float32)
    amq_ens = (amq_sum / 3.0).astype(np.float32)

    # Select best (topk, tau) STRICTLY on internal creator-disjoint Val14 (zero peeking at test300!)
    best_cfg, best_val_sc, best_vr_ens = (45, 0.07), -1.0, None
    for tk in (35, 50, 75):
        for tau in (0.06, 0.07, 0.08):
            vd, _ = knn_country_probs_gpu(ep_ens[va_idx], va_cats, va_cr_ids, ep_ens[tr_idx], tr_cats, tr_cc_ids, tr_cr_ids, cc_vocab, tau=tau, topk=tk)
            vr = eval_per_category_val(va_meta, vd, cat_id_list)
            sc_v = vr["top1_pct"] + 0.35 * vr["top5_pct"]
            print(f"    [Val14 kNN sweep] topk={tk:2d}, tau={tau:.2f} -> Top1={vr['top1_pct']:5.2f}%, Top5={vr['top5_pct']:5.2f}%", flush=True)
            if sc_v > best_val_sc:
                best_val_sc = sc_v
                best_cfg = (tk, tau)
                best_vr_ens = vr
    best_tk, best_tau = best_cfg
    print(f"  LOCKED Val14 kNN hyperparams: topk={best_tk}, tau={best_tau:.2f} (Top1={best_vr_ens['top1_pct']:.2f}%, Top5={best_vr_ens['top5_pct']:.2f}%)", flush=True)

    md_ens, _ = knn_country_probs_gpu(emq_ens, mcq_cats, None, ep_ens, all_cats, all_cc_ids, all_cr_ids, cc_vocab, tau=best_tau, topk=best_tk)
    m_ens_knn, m_ens_knn_per = eval_ah66_isolated_mcq(ah_mcq_spec, md_ens)
    m_ens_hyb, m_ens_hyb_per = eval_ah66_isolated_mcq(
        ah_mcq_spec, md_ens, [{cc_vocab[j]: float(pr) for j, pr in enumerate(r)} for r in amq_ens], 0.35
    )
    ah_d_ens, _ = knn_country_probs_gpu(eah_ens, ah14_cats, None, ep_ens, all_cats, all_cc_ids, all_cr_ids, cc_vocab, tau=best_tau, topk=best_tk)
    t3_d_ens, t3_matches_ens = knn_country_probs_gpu(
        et3_ens, t300_cats, None, ep_ens, all_cats, all_cc_ids, all_cr_ids, cc_vocab, tau=best_tau, topk=best_tk, return_top_matches=True
    )

    results["B3_DUAL_ens3_10k"] = {
        "val14": best_vr_ens,
        "locked_knn": {"topk": best_tk, "tau": best_tau},
        "mcq_knn": m_ens_knn,
        "mcq_hyb": m_ens_hyb,
    }
    mcq_preds_all["B3_DUAL_ens3_10k_knn"] = m_ens_knn_per
    mcq_preds_all["B3_DUAL_ens3_10k"] = m_ens_hyb_per
    ah14_knn_all["B3_DUAL_ens3_10k"], ah14_aux_all["B3_DUAL_ens3_10k"] = ah_d_ens, aah_ens.astype(np.float16)
    t300_knn_all["B3_DUAL_ens3_10k"], t300_aux_all["B3_DUAL_ens3_10k"] = t3_d_ens, at3_ens.astype(np.float16)
    t300_matches_best = [
        [{"g_id": bank_meta[gi]["id"], "cat_id": bank_meta[gi]["cat_id"], "country": cc, "sim": sim} for gi, sim, cc in ml]
        for ml in t3_matches_ens
    ]
    print(f"  [B3_DUAL_ens3_10k  ] Val14: Top1={best_vr_ens['top1_pct']:5.2f}%, Top5={best_vr_ens['top5_pct']:5.2f}% | MCQ kNN={m_ens_knn} | kNN+Aux={m_ens_hyb}", flush=True)

    # Export all outputs cleanly for zero-GPU local analysis & locked official_test_300 showdown on Mac!
    (args.output_dir / "v2_summary.json").write_text(
        json.dumps({
            "gpu": torch.cuda.get_device_name(0),
            "elapsed_min": round((time.monotonic() - t0) / 60.0, 2),
            "n_images": len(manifest),
            "n_bank_crops": len(bank_meta),
            "n_train_crops": int(len(tr_idx)),
            "n_val_crops": int(len(va_idx)),
            "n_countries": len(cc_vocab),
            "n_creators": len(cr_vocab),
            "cat_counts": dict(cat_counts),
            "cc_vocab": cc_vocab,
            "models": results,
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    (args.output_dir / "v2_mcq_preds.json").write_text(json.dumps(mcq_preds_all, indent=2), encoding="utf-8")
    (args.output_dir / "v2_ah14_meta.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ah14_meta), encoding="utf-8")
    (args.output_dir / "v2_t300_meta.jsonl").write_text("".join(json.dumps(x) + "\n" for x in t300_meta), encoding="utf-8")
    (args.output_dir / "v2_ah14_knn.json").write_text(json.dumps(ah14_knn_all), encoding="utf-8")
    (args.output_dir / "v2_t300_knn.json").write_text(json.dumps(t300_knn_all), encoding="utf-8")
    (args.output_dir / "v2_t300_top_matches.json").write_text(json.dumps(t300_matches_best), encoding="utf-8")
    np.savez_compressed(args.output_dir / "v2_ah14_aux.npz", **ah14_aux_all)
    np.savez_compressed(args.output_dir / "v2_t300_aux.npz", **t300_aux_all)
    torch.save(
        {
            "taxonomy": cat_id_list,
            "cc_vocab": cc_vocab,
            "hidden_dim": 1024,
            "out_dim": 512,
            "in_dim": 2304,
            "states": ens_states,
        },
        args.output_dir / "geocuenet_v2_proj_ens3.pt",
    )
    print(f"\nCompleted GeoCueNet v2 10k Scaled Run in {(time.monotonic()-t0)/60:.2f} min!", flush=True)


if __name__ == "__main__":
    main()
