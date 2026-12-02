"""Plan A Small-Scale Pilot Worker (Colab L4):
Object-Level Geo-Contrastive Learning (`GeoCueNet`) across 20 GeoGuessr Physical Cue Categories.

Pipeline (all in ~13-16 min on a single Colab L4):
  Stage 1: Zero-429 pipelined OSV-5M shard streaming (3,000 country-balanced creator-disjoint
           images) + 3-group `IDEA-Research/grounding-dino-tiny` 20-category detection +
           4-stage quality hygiene filter (area, zero-sky/anti-dashboard, NMS, sharpness).
           Also runs identical 20-cue detection on `author_holdout_66` + loads exact 127
           isolated crops from `base_8b_ah66_isolated_mcq.jsonl`.
  Stage 2: Dual frozen feature extraction (`facebook/dinov2-base` CLS+patch + `geolocal/StreetCLIP`)
           and immediate frozen baselines (A0 StreetCLIP, A1 Frozen DINOv2+StreetCLIP).
  Stage 3: Train `GeoCueNet-Proj` (Category-Conditioned Residual GeoProjector with Same-Category
           Batching + Creator-Masked Multi-Scale Geo-Weighted SupCon Loss + Hard-Neighbor Margin).
  Stage 4: Train `GeoCueNet-ViT` (End-to-End pixel fine-tuning of `DINOv2-base` top-3 transformer
           blocks + Category-Conditioned GeoProjector on real 224x224 crops with Same-Category
           Geo-SupCon Loss), proving whether pixel-level ViT adaptation improves over frozen features!
  Stage 5: Comprehensive evaluation across:
           - Internal creator-disjoint val (20-category per-class discriminative leaderboard!)
           - `author_holdout_66` 127 isolated crops 5-way hard-neighbor MCQ (ALL / Non-Text / Text)
           - Exports compact `.npz` embeddings, per-crop metadata, and retrieval thumbnail showcase!
"""
import argparse
import gc
import hashlib
import inspect
import io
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
import requests
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance, ImageOps
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    CLIPModel,
    CLIPProcessor,
)

OSV = "https://huggingface.co/datasets/osv5m/osv5m/resolve/cff33609b56b54d8743b7ee7a416eb8433e9a681"
GDINO_ID = "IDEA-Research/grounding-dino-tiny"
DINO_ID = "facebook/dinov2-base"
STREETCLIP_ID = "geolocal/StreetCLIP"

SEED = 20261126


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def clean_pil(payload: bytes, max_edge: int = 768) -> Image.Image:
    with Image.open(io.BytesIO(payload)) as im:
        rgb = ImageOps.exif_transpose(im).convert("RGB")
    if max(rgb.size) > max_edge:
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return Image.frombytes("RGB", rgb.size, rgb.tobytes())


def laplacian_var(crop: Image.Image) -> float:
    g = np.asarray(crop.convert("L").resize((64, 64), Image.Resampling.BILINEAR), dtype=np.float32)
    lap = -4.0 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    return float(lap.var())


def box_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    aa = max(1e-6, (a[2] - a[0]) * (a[3] - a[1]))
    ba = max(1e-6, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (aa + ba - inter)


def crop_square_224(im: Image.Image, box_px, pad_frac: float = 0.08) -> Image.Image:
    w, h = im.size
    x1, y1, x2, y2 = box_px
    bw, bh = max(8.0, x2 - x1), max(8.0, y2 - y1)
    px = max(bw * pad_frac, max(0.0, (44.0 - bw) / 2.0))
    py = max(bh * pad_frac, max(0.0, (44.0 - bh) / 2.0))
    cx1, cy1 = max(0, int(round(x1 - px))), max(0, int(round(y1 - py)))
    cx2, cy2 = min(w, int(round(x2 + px))), min(h, int(round(y2 + py)))
    c = im.crop((cx1, cy1, cx2, cy2))
    # Pad gently to preserve aspect ratio without extreme distortion (limit ratio to 2.2)
    cw, ch = c.size
    if cw < 16 or ch < 16:
        c = c.resize((max(16, cw), max(16, ch)), Image.Resampling.LANCZOS)
        cw, ch = c.size
    c = c.resize((224, 224), Image.Resampling.LANCZOS)
    return Image.frombytes("RGB", c.size, c.tobytes())


def pil_to_jpeg_bytes(im: Image.Image, quality: int = 85) -> bytes:
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def map_gdino_label_to_cat(raw_label: str, group_cats):
    """Map GroundingDINO decoded phrase cleanly back to one canonical category in `group_cats`."""
    s = re.sub(r"[^a-z0-9\s-]", " ", str(raw_label).lower()).strip()
    if not s:
        return None
    s_tokens = set(s.split())
    best_cat, best_score = None, 0.0
    for cat in group_cats:
        p = cat["prompt"].lower()
        if s == p or s in p or p in s:
            sc = 10.0 + len(s) / max(1.0, len(p))
        else:
            p_tokens = set(re.sub(r"[^a-z0-9\s-]", " ", p).split()) - {"or", "and", "of", "the", "a"}
            ov = len(s_tokens & p_tokens)
            sc = ov / max(1.0, len(s_tokens)) if ov > 0 else 0.0
        if sc > best_score:
            best_score = sc
            best_cat = cat
    return best_cat if best_score >= 0.4 else None


def map_open_label_to_20(label: str) -> str:
    """Map open-ended labels from `base_8b_ah66_isolated_mcq.jsonl` to closest of 20 canonical IDs."""
    s = label.lower()
    rules = [
        ("license_plate", r"plate|registration"),
        ("chevron_sign", r"chevron|curve arrow"),
        ("bollard", r"bollard|delineator|milestone|kilometer|km post|reflector post"),
        ("traffic_light", r"traffic light|signal light"),
        ("guardrail", r"guardrail|guard rail|barrier|railing"),
        ("road_marking", r"marking|centerline|center line|crosswalk|zebra|lane line|stripe|arrow on road"),
        ("curb_sidewalk", r"curb|kerb|sidewalk|pavement|cobblestone|paving"),
        ("utility_pole", r"utility pole|electric|power pole|telephone pole|telegraph|wooden pole|concrete pole|pole with wire"),
        ("streetlight", r"street\s?light|lamp\s?post|light pole"),
        ("bus_stop", r"bus stop|bus shelter"),
        ("mailbox", r"mail\s?box|post\s?box"),
        ("trash_bin", r"trash|garbage|rubbish|bin|dumpster"),
        ("fire_hydrant", r"hydrant"),
        ("text_sign", r"text|shop|store|billboard|banner|cafe|restaurant|hotel|pharmacy|street name|house number|business|advertisement|poster"),
        ("road_sign", r"sign|stop|speed limit|yield|highway|route|direction"),
        ("vehicle", r"car|sedan|suv|truck|van|bus|taxi|motorcycle|scooter|bike|tuk|pickup|vehicle"),
        ("building_roof", r"roof|building|house|facade|balcony|window|water tank|solar|architecture|cabin|shed|hut|temple|church|mosque"),
        ("fence_wall", r"fence|wall|gate|hedge|stone wall|corrugated"),
        ("vegetation", r"tree|palm|cactus|banana|bush|plant|canopy|forest|pine|birch|eucalyptus|shrub|grass|hillside|flower"),
        ("soil_surface", r"soil|dirt|gravel|asphalt|road surface|sand|rock|mud|terrain|ground|beach"),
    ]
    for cid, pat in rules:
        if re.search(pat, s):
            return cid
    return "building_roof"


def download_shard_images(slot: int, wanted_rows, tmp_dir: Path):
    url = f"{OSV}/images/train/{slot:02}.zip"
    zpath = tmp_dir / f"shard_{slot:02}.zip"
    by_member = {r["archive_member"]: r for r in wanted_rows}
    last_err = None
    for attempt in range(4):
        try:
            with requests.get(url, stream=True, timeout=(30, 180)) as resp:
                resp.raise_for_status()
                with zpath.open("wb") as f:
                    for chunk in resp.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            f.write(chunk)
            break
        except Exception as e:
            last_err = e
            if zpath.exists():
                zpath.unlink()
            time.sleep(3 * (attempt + 1))
    else:
        raise RuntimeError(f"Failed downloading shard {slot:02}: {last_err}")

    out_rows, out_imgs = [], []
    try:
        with zipfile.ZipFile(zpath) as z:
            for member, row in by_member.items():
                payload = z.read(member)
                if row.get("sha256") and hashlib.sha256(payload).hexdigest() != row["sha256"]:
                    raise ValueError(f"SHA mismatch for {row['id']} in shard {slot:02}")
                out_rows.append(row)
                out_imgs.append(clean_pil(payload, max_edge=768))
    finally:
        if zpath.exists():
            zpath.unlink()
    return slot, out_rows, out_imgs


@torch.inference_mode()
def detect_20_cues_batch(gd_model, gd_proc, pil_imgs, groups, pp_kwarg_name: str, batch_size: int = 8):
    """Run 3 semantic prompt groups on `pil_imgs` with GroundingDINO-Tiny and apply 4-stage hygiene."""
    n = len(pil_imgs)
    per_img_cands = [[] for _ in range(n)]
    top_sky_allowed = {"utility_pole", "streetlight", "traffic_light", "building_roof", "vegetation"}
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
                    if area_frac < cat.get("min_area", 0.002) or area_frac > cat.get("max_area", 0.40):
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

    # Per-image NMS + sharpness filter + category-diverse top-6 cap (max 2 per category)
    cleaned_crops = []
    for idx, cands in enumerate(per_img_cands):
        im = pil_imgs[idx]
        cands.sort(key=lambda x: -x["score"])
        kept = []
        cat_count = Counter()
        # Pass A: take best 1 per unique category first (maximizes 20-cue diversity!)
        # Pass B: allow up to 2nd box per category if total < 6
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
                    "jpeg": pil_to_jpeg_bytes(crop_im, quality=85),
                })
        cleaned_crops.append(kept)
    return cleaned_crops


@torch.inference_mode()
def extract_dual_embeddings(dino_model, dino_proc, sc_model, sc_proc, jpeg_list, batch_size: int = 128):
    """Extract L2-normalized DINOv2 (CLS 768 + mean-patch 768 = 1536) and StreetCLIP (768)."""
    dino_chunks, sc_chunks = [], []
    for s in range(0, len(jpeg_list), batch_size):
        b_imgs = [Image.open(io.BytesIO(jb)).convert("RGB") for jb in jpeg_list[s:s + batch_size]]
        # DINOv2-base
        d_in = dino_proc(images=b_imgs, return_tensors="pt").to("cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            d_out = dino_model(**d_in).last_hidden_state
            cls_tok = F.normalize(d_out[:, 0, :].float(), dim=-1)
            patch_mean = F.normalize(d_out[:, 1:, :].mean(dim=1).float(), dim=-1)
            d_feat = F.normalize(torch.cat([cls_tok, patch_mean], dim=-1), dim=-1)
        dino_chunks.append(d_feat.cpu().numpy().astype(np.float16))

        # StreetCLIP ViT-L/14
        s_in = sc_proc(images=b_imgs, return_tensors="pt").to("cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            s_feat = sc_model.get_image_features(**s_in)
            if not isinstance(s_feat, torch.Tensor):
                s_feat = s_feat.pooler_output if hasattr(s_feat, "pooler_output") else s_feat[0]
            s_feat = F.normalize(s_feat.float(), dim=-1)
        sc_chunks.append(s_feat.cpu().numpy().astype(np.float16))

    d_all = np.concatenate(dino_chunks, axis=0) if dino_chunks else np.zeros((0, 1536), dtype=np.float16)
    s_all = np.concatenate(sc_chunks, axis=0) if sc_chunks else np.zeros((0, 768), dtype=np.float16)
    return d_all, s_all


def haversine_matrix_torch(lat_rad, lon_rad):
    dlat = lat_rad[:, None] - lat_rad[None, :]
    dlon = lon_rad[:, None] - lon_rad[None, :]
    a = torch.sin(dlat / 2.0) ** 2 + torch.cos(lat_rad[:, None]) * torch.cos(lat_rad[None, :]) * torch.sin(dlon / 2.0) ** 2
    return 2.0 * 6371.0088 * torch.asin(torch.clamp(torch.sqrt(torch.clamp(a, min=0.0)), max=1.0))


class GeoCueProjector(nn.Module):
    """Category-Conditioned Residual GeoProjector mapping [DINOv2_1536 + StreetCLIP_768] -> 512-d geo sphere."""

    def __init__(self, in_dim: int = 2304, out_dim: int = 512, n_cats: int = 20, n_countries: int = 210, dropout: float = 0.25):
        super().__init__()
        self.cat_emb = nn.Embedding(n_cats, 64)
        self.in_norm = nn.LayerNorm(in_dim)
        self.base_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.res_mlp = nn.Sequential(
            nn.Linear(in_dim + 64, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(768, out_dim),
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


def same_category_geo_supcon_loss(emb, cc_logits, cat_idx, cc_idx, creator_idx, lat_rad, lon_rad, scale):
    """Creator-Masked Multi-Scale Geo-Weighted SupCon Loss STRICTLY within identical categories!
    Same-category neighboring-country pairs (<1500 km) receive 2.0x hard-negative contrast weight.
    """
    emb = emb.float()
    cc_logits = cc_logits.float()
    scale = scale.float()
    bs = emb.shape[0]
    sim = (emb @ emb.T) * scale  # [B, B]
    dist = haversine_matrix_torch(lat_rad, lon_rad)  # [B, B] in km

    eye = torch.eye(bs, dtype=torch.bool, device=emb.device)
    same_cat = cat_idx[:, None] == cat_idx[None, :]
    same_creator = creator_idx[:, None] == creator_idx[None, :]
    same_cc = cc_idx[:, None] == cc_idx[None, :]

    # Valid comparison pool: SAME category, NOT self, and exclude same-creator close duplicates from positives!
    valid_pool = same_cat & (~eye)
    diff_creator_pool = valid_pool & (~same_creator)

    # Multi-scale positive affinity (strictly diff-creator same-category!)
    pos_w = (
        0.50 * torch.exp(-dist / 250.0) * same_cc.float()
        + 0.35 * torch.exp(-dist / 750.0) * same_cc.float()
        + 0.15 * torch.exp(-dist / 500.0) * (dist <= 600.0).float()
    ) * diff_creator_pool.float()

    # Keep only anchors that have at least one valid diff-creator positive in the batch
    pos_sum = pos_w.sum(dim=1)
    has_pos = pos_sum > 1e-4

    # Hard-negative upweighting for same-category DIFFERENT-country geographic neighbors (<1500 km)
    # and same-creator far pairs (>300 km, camera-car shortcut busting!)
    neg_weight = torch.ones_like(sim)
    hard_neighbor_neg = diff_creator_pool & (~same_cc) & (dist <= 1500.0)
    hard_creator_neg = valid_pool & same_creator & (dist >= 300.0)
    neg_weight = neg_weight + 1.0 * hard_neighbor_neg.float() + 1.5 * hard_creator_neg.float()

    # Mask out non-same-category entries AND same-creator near entries (<300 km) from denominator
    denom_mask = valid_pool & (~(same_creator & (dist < 300.0)))
    logits_masked = sim + torch.log(neg_weight.clamp(min=1e-6))
    logits_masked = logits_masked.masked_fill(~denom_mask, -1e9)
    log_prob = F.log_softmax(logits_masked, dim=1)

    if int(has_pos.sum().item()) > 0:
        q_pos = pos_w[has_pos] / pos_sum[has_pos, None]
        l_supcon = -(q_pos * log_prob[has_pos]).sum(dim=1).mean()
    else:
        l_supcon = torch.zeros((), device=emb.device)

    l_cc = F.cross_entropy(cc_logits, cc_idx, label_smoothing=0.05)
    return l_supcon + 0.30 * l_cc, float(l_supcon.detach().item()), float(l_cc.detach().item())


def build_same_category_batches(cat_indices: np.ndarray, batch_size: int, cats_per_batch: int, rng: random.Random):
    """Yield batches where each batch contains `cats_per_batch` categories with large per-category groups."""
    by_cat = defaultdict(list)
    for idx, c in enumerate(cat_indices):
        by_cat[int(c)].append(idx)
    valid_cats = [c for c, lst in by_cat.items() if len(lst) >= 8]
    for c in valid_cats:
        rng.shuffle(by_cat[c])
    per_cat_k = max(8, batch_size // cats_per_batch)
    # Build chunks per category
    chunks = []
    for c in valid_cats:
        lst = by_cat[c]
        for s in range(0, len(lst), per_cat_k):
            ch = lst[s:s + per_cat_k]
            if len(ch) >= 6:
                chunks.append(ch)
    rng.shuffle(chunks)
    batches = []
    for s in range(0, len(chunks), cats_per_batch):
        b = [idx for ch in chunks[s:s + cats_per_batch] for idx in ch]
        if len(b) >= 16:
            batches.append(b)
    return batches


def knn_country_probs(
    q_embs: np.ndarray,
    q_cats: np.ndarray,
    q_creators: np.ndarray,
    g_embs: np.ndarray,
    g_cats: np.ndarray,
    g_ccs: list,
    g_creators: np.ndarray,
    tau: float = 0.07,
    topk: int = 35,
):
    """Same-category creator-disjoint cosine kNN country posterior distribution per crop."""
    # Pre-index gallery by category for instant exact same-category retrieval
    g_by_cat = defaultdict(list)
    for i, c in enumerate(g_cats):
        g_by_cat[int(c)].append(i)
    g_by_cat = {c: np.array(idxs, dtype=np.int64) for c, idxs in g_by_cat.items()}

    out_dists = []
    out_top_matches = []
    for qi in range(len(q_embs)):
        cid = int(q_cats[qi])
        pool = g_by_cat.get(cid)
        if pool is None or len(pool) < 5:
            pool = np.arange(len(g_embs), dtype=np.int64)
        # Strictly exclude same creator
        qc = q_creators[qi]
        if qc:
            pool = pool[g_creators[pool] != qc]
        if len(pool) == 0:
            out_dists.append({})
            out_top_matches.append([])
            continue
        sims = g_embs[pool] @ q_embs[qi]
        k = min(topk, len(pool))
        top_local = np.argpartition(-sims, k - 1)[:k]
        top_local = top_local[np.argsort(-sims[top_local])]
        top_sims = sims[top_local].astype(np.float64)
        top_g = pool[top_local]

        w = np.exp((top_sims - top_sims[0]) / tau)
        w /= w.sum()
        cc_mass = defaultdict(float)
        for gi, wi in zip(top_g, w):
            cc_mass[g_ccs[int(gi)]] += float(wi)
        out_dists.append(dict(cc_mass))
        out_top_matches.append([(int(top_g[j]), float(top_sims[j]), g_ccs[int(top_g[j])]) for j in range(min(5, k))])
    return out_dists, out_top_matches


def eval_per_category_val(q_meta, q_dists, cat_id_list):
    """Compute Top-1 / Top-5 country retrieval accuracy overall and per each of the 20 categories!"""
    by_cat = defaultdict(lambda: [0, 0, 0])  # [n, top1, top5]
    tot_n, tot_t1, tot_t5 = 0, 0, 0
    for m, dist in zip(q_meta, q_dists):
        tcc = m["country"]
        cid = m["cat_id"]
        ranked = [c for c, _ in sorted(dist.items(), key=lambda kv: -kv[1])]
        h1 = int(bool(ranked) and ranked[0] == tcc)
        h5 = int(tcc in ranked[:5])
        by_cat[cid][0] += 1
        by_cat[cid][1] += h1
        by_cat[cid][2] += h5
        tot_n += 1
        tot_t1 += h1
        tot_t5 += h5
    per_cat = {}
    for cid in cat_id_list:
        n, t1, t5 = by_cat[cid]
        per_cat[cid] = {
            "n": n,
            "top1_pct": round(100.0 * t1 / max(1, n), 1),
            "top5_pct": round(100.0 * t5 / max(1, n), 1),
        }
    return {
        "n_crops": tot_n,
        "top1_pct": round(100.0 * tot_t1 / max(1, tot_n), 2),
        "top5_pct": round(100.0 * tot_t5 / max(1, tot_n), 2),
        "per_cat": per_cat,
    }


def eval_ah66_isolated_mcq(mcq_spec, q_dists, aux_cc_probs=None, aux_alpha: float = 0.0):
    """Score the exact 127 isolated crops 5-way hard-neighbor MCQ benchmark (apples-to-apples vs 8B!)."""
    ok_all, ok_nt, ok_tx = 0, 0, 0
    n_nt = sum(not x["is_text_like"] for x in mcq_spec)
    n_tx = sum(x["is_text_like"] for x in mcq_spec)
    per_crop = []
    for idx, (item, dist) in enumerate(zip(mcq_spec, q_dists)):
        opts = item["options"]
        raw_sc = {}
        for cc in opts:
            p_knn = dist.get(cc, 1e-4)
            if aux_cc_probs is not None and aux_alpha > 0.0:
                p_aux = aux_cc_probs[idx].get(cc, 1e-4)
                p = (1.0 - aux_alpha) * p_knn + aux_alpha * p_aux
            else:
                p = p_knn
            raw_sc[cc] = p
        s_tot = sum(raw_sc.values())
        probs = {cc: round(v / max(1e-9, s_tot), 5) for cc, v in raw_sc.items()}
        pred_cc = max(probs.items(), key=lambda kv: kv[1])[0]
        hit = int(pred_cc == item["true_country"])
        ok_all += hit
        if item["is_text_like"]:
            ok_tx += hit
        else:
            ok_nt += hit
        per_crop.append({"id": item["id"], "crop_idx": item["crop_idx"], "probs": probs, "pred": pred_cc, "correct": bool(hit)})
    return {
        "all_pct": round(100.0 * ok_all / max(1, len(mcq_spec)), 2),
        "nontxt_pct": round(100.0 * ok_nt / max(1, n_nt), 2),
        "txt_pct": round(100.0 * ok_tx / max(1, n_tx), 2),
    }, per_crop


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_dir", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--gdino-bs", type=int, default=8)
    parser.add_argument("--proj-epochs", type=int, default=35)
    parser.add_argument("--vit-epochs", type=int, default=10)
    args = parser.parse_args()

    set_seed(SEED)
    t_global = time.monotonic()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = args.output_dir / "tmp"
    tmp_dir.mkdir(exist_ok=True)

    tax = json.loads((args.input_dir / "geoguessr_cue_taxonomy.json").read_text(encoding="utf-8"))
    groups = tax["detector_groups"]
    cat_list = [c for g in groups for c in g["categories"]]
    cat_id_list = [c["id"] for c in cat_list]
    cat_to_idx = {cid: i for i, cid in enumerate(cat_id_list)}
    print(f"Loaded {len(cat_id_list)} GeoGuessr physical cue categories across {len(groups)} detector groups on {torch.cuda.get_device_name(0)}.", flush=True)

    manifest = [json.loads(l) for l in (args.input_dir / "pilot_manifest.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ah_rows = [json.loads(l) for l in (args.input_dir / "author_holdout_multiscale.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    ah_mcq_spec = [json.loads(l) for l in (args.input_dir / "base_8b_ah66_isolated_mcq.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    # =========================================================================
    # STAGE 1: Stream 3,000 OSV-5M Images & Harvest 20-Cue Crops with GroundingDINO-Tiny
    # =========================================================================
    print(f"\n=== Stage 1: Loading {GDINO_ID} & Streaming {len(manifest)} Images ===", flush=True)
    gd_proc = AutoProcessor.from_pretrained(GDINO_ID)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).to("cuda").eval()
    pp_sig = inspect.signature(gd_proc.post_process_grounded_object_detection).parameters
    pp_kwarg = "threshold" if "threshold" in pp_sig else "box_threshold"
    print(f"Loaded {GDINO_ID} (pp_kwarg={pp_kwarg!r}, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB)", flush=True)

    # First run identical 20-cue detector on author_holdout_66 + load exact 127 isolated MCQ crops!
    ah_imgs_by_id = {}
    with zipfile.ZipFile(args.input_dir / "author-holdout-eval.zip") as z:
        for r in ah_rows:
            payload = z.read(r["image"])
            if hashlib.sha256(payload).hexdigest() != r["sha256"]:
                raise ValueError(f"AH66 SHA mismatch: {r['id']}")
            ah_imgs_by_id[r["id"]] = clean_pil(payload, max_edge=768)

    ah_pil_list = [ah_imgs_by_id[r["id"]] for r in ah_rows]
    ah_20_raw = detect_20_cues_batch(gd_model, gd_proc, ah_pil_list, groups, pp_kwarg, batch_size=args.gdino_bs)
    ah20_meta, ah20_jpegs = [], []
    for r, crops in zip(ah_rows, ah_20_raw):
        for ci, cr in enumerate(crops):
            ah20_meta.append({
                "id": r["id"], "crop_idx": ci, "country": r["country"],
                "latitude": r["latitude"], "longitude": r["longitude"],
                "attribution": "", "cat_id": cr["cat_id"], "cat_idx": cat_to_idx[cr["cat_id"]],
                "score": cr["score"], "bbox_1000": cr["bbox_1000"], "area_frac": cr["area_frac"],
            })
            ah20_jpegs.append(cr["jpeg"])
    print(f"Detected {len(ah20_meta)} 20-cue crops across {sum(bool(x) for x in ah_20_raw)}/66 author_holdout_66 images: {dict(Counter(m['cat_id'] for m in ah20_meta).most_common(10))}", flush=True)

    # Exact 127 isolated MCQ crops from author_holdout_66
    mcq_meta, mcq_jpegs = [], []
    for item in ah_mcq_spec:
        im = ah_imgs_by_id[item["id"]]
        w, h = im.size
        b = item["bbox_1000"]
        box_px = [b[0] / 1000 * w, b[1] / 1000 * h, b[2] / 1000 * w, b[3] / 1000 * h]
        cid = map_open_label_to_20(item["label"])
        mcq_meta.append({
            "id": item["id"], "crop_idx": item["crop_idx"], "country": item["true_country"],
            "label": item["label"], "cat_id": cid, "cat_idx": cat_to_idx[cid],
            "is_text_like": item["is_text_like"], "attribution": "",
        })
        mcq_jpegs.append(pil_to_jpeg_bytes(crop_square_224(im, box_px, pad_frac=0.08), quality=88))
    print(f"Prepared {len(mcq_meta)} exact isolated MCQ crops mapped to 20-cue taxonomy: {dict(Counter(m['cat_id'] for m in mcq_meta).most_common(8))}", flush=True)

    # Pipelined shard download + GroundingDINO detection for all 3,000 pilot images
    by_slot = defaultdict(list)
    for r in manifest:
        by_slot[int(r["slot"])].append(r)
    slots = sorted(by_slot.keys())

    q_shards = queue.Queue(maxsize=2)
    dl_err = []

    def producer():
        try:
            for sl in slots:
                res = download_shard_images(sl, by_slot[sl], tmp_dir)
                q_shards.put(res)
        except Exception as e:
            dl_err.append(e)
        finally:
            q_shards.put(None)

    th = threading.Thread(target=producer, daemon=True)
    th.start()

    pilot_meta, pilot_jpegs = [], []
    imgs_done = 0
    t_det = time.monotonic()
    while True:
        item = q_shards.get()
        if item is None:
            break
        sl, s_rows, s_imgs = item
        crops_per_img = detect_20_cues_batch(gd_model, gd_proc, s_imgs, groups, pp_kwarg, batch_size=args.gdino_bs)
        for r, crops in zip(s_rows, crops_per_img):
            for ci, cr in enumerate(crops):
                pilot_meta.append({
                    "id": r["id"], "crop_idx": ci, "split": r["split"],
                    "country": r["country"], "latitude": float(r["latitude"]), "longitude": float(r["longitude"]),
                    "attribution": str(r.get("attribution") or r["id"]).strip().lower(),
                    "cat_id": cr["cat_id"], "cat_idx": cat_to_idx[cr["cat_id"]],
                    "score": cr["score"], "bbox_1000": cr["bbox_1000"], "area_frac": cr["area_frac"],
                })
                pilot_jpegs.append(cr["jpeg"])
        imgs_done += len(s_rows)
        if sl % 5 == 4 or imgs_done == len(manifest):
            print(f"  [Harvest] shard {sl:02d}/{slots[-1]:02d} | imgs={imgs_done}/{len(manifest)} | crops={len(pilot_meta)} | elapsed={(time.monotonic()-t_det)/60:.1f}m", flush=True)
    th.join()
    if dl_err:
        raise dl_err[0]

    cat_dist = Counter(m["cat_id"] for m in pilot_meta)
    print(f"Harvested {len(pilot_meta)} clean 20-cue crops from {imgs_done} images in {(time.monotonic()-t_det)/60:.1f}m!", flush=True)
    print("  20-category crop distribution:", dict(cat_dist.most_common()), flush=True)

    del gd_model, gd_proc
    gc.collect()
    torch.cuda.empty_cache()

    # =========================================================================
    # STAGE 2: Dual Frozen Feature Extraction (DINOv2-base + StreetCLIP ViT-L/14)
    # =========================================================================
    print(f"\n=== Stage 2: Extracting Dual Frozen Embeddings ({DINO_ID} + {STREETCLIP_ID}) ===", flush=True)
    t_enc = time.monotonic()
    dino_proc = AutoImageProcessor.from_pretrained(DINO_ID)
    dino_model = AutoModel.from_pretrained(DINO_ID).to("cuda").eval()
    sc_proc = CLIPProcessor.from_pretrained(STREETCLIP_ID)
    sc_model = CLIPModel.from_pretrained(STREETCLIP_ID).to("cuda").eval()

    p_dino, p_sc = extract_dual_embeddings(dino_model, dino_proc, sc_model, sc_proc, pilot_jpegs, batch_size=128)
    ah20_dino, ah20_sc = extract_dual_embeddings(dino_model, dino_proc, sc_model, sc_proc, ah20_jpegs, batch_size=128)
    mcq_dino, mcq_sc = extract_dual_embeddings(dino_model, dino_proc, sc_model, sc_proc, mcq_jpegs, batch_size=128)
    print(f"Extracted dual embeddings in {(time.monotonic()-t_enc)/60:.2f}m | pilot={p_dino.shape}, ah20={ah20_dino.shape}, mcq={mcq_dino.shape}", flush=True)

    del sc_model, sc_proc
    gc.collect()
    torch.cuda.empty_cache()

    # Split indices
    tr_idx = np.array([i for i, m in enumerate(pilot_meta) if m["split"] == "train"], dtype=np.int64)
    va_idx = np.array([i for i, m in enumerate(pilot_meta) if m["split"] == "val"], dtype=np.int64)
    tr_meta = [pilot_meta[i] for i in tr_idx]
    va_meta = [pilot_meta[i] for i in va_idx]

    tr_cats = np.array([m["cat_idx"] for m in tr_meta], dtype=np.int64)
    va_cats = np.array([m["cat_idx"] for m in va_meta], dtype=np.int64)
    ah20_cats = np.array([m["cat_idx"] for m in ah20_meta], dtype=np.int64)
    mcq_cats = np.array([m["cat_idx"] for m in mcq_meta], dtype=np.int64)

    tr_creators = np.array([m["attribution"] for m in tr_meta])
    va_creators = np.array([m["attribution"] for m in va_meta])
    tr_ccs = [m["country"] for m in tr_meta]
    all_ccs = [m["country"] for m in pilot_meta]
    all_cats = np.array([m["cat_idx"] for m in pilot_meta], dtype=np.int64)
    all_creators = np.array([m["attribution"] for m in pilot_meta])

    def norm_concat(d_arr, s_arr, w_d=1.0, w_s=1.0):
        x = np.concatenate([w_d * d_arr.astype(np.float32), w_s * s_arr.astype(np.float32)], axis=-1)
        x /= np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))
        return x

    # Baseline A0 (Frozen StreetCLIP) & Baseline A1 (Frozen DINOv2 + StreetCLIP)
    print("\n=== Evaluating Frozen Baselines (A0 StreetCLIP, A1 DINOv2+StreetCLIP) ===", flush=True)
    a0_p = p_sc.astype(np.float32)
    a0_mcq = mcq_sc.astype(np.float32)
    a1_p = norm_concat(p_dino, p_sc, 1.0, 1.0)
    a1_mcq = norm_concat(mcq_dino, mcq_sc, 1.0, 1.0)

    a0_va_d, _ = knn_country_probs(a0_p[va_idx], va_cats, va_creators, a0_p[tr_idx], tr_cats, tr_ccs, tr_creators)
    a0_val_res = eval_per_category_val(va_meta, a0_va_d, cat_id_list)
    a0_mcq_d, _ = knn_country_probs(a0_mcq, mcq_cats, np.array([""] * len(mcq_meta)), a0_p, all_cats, all_ccs, all_creators)
    a0_mcq_res, _ = eval_ah66_isolated_mcq(ah_mcq_spec, a0_mcq_d)
    print(f"  [A0 Frozen StreetCLIP] Val20: Top1={a0_val_res['top1_pct']}%, Top5={a0_val_res['top5_pct']}% | AH66 MCQ: {a0_mcq_res}", flush=True)

    a1_va_d, _ = knn_country_probs(a1_p[va_idx], va_cats, va_creators, a1_p[tr_idx], tr_cats, tr_ccs, tr_creators)
    a1_val_res = eval_per_category_val(va_meta, a1_va_d, cat_id_list)
    a1_mcq_d, _ = knn_country_probs(a1_mcq, mcq_cats, np.array([""] * len(mcq_meta)), a1_p, all_cats, all_ccs, all_creators)
    a1_mcq_res, a1_mcq_per = eval_ah66_isolated_mcq(ah_mcq_spec, a1_mcq_d)
    print(f"  [A1 Frozen DINO+SC]    Val20: Top1={a1_val_res['top1_pct']}%, Top5={a1_val_res['top5_pct']}% | AH66 MCQ: {a1_mcq_res}", flush=True)

    # =========================================================================
    # STAGE 3: Train GeoCueNet-Proj (Same-Category Geo-Weighted SupCon on Frozen Dual Features)
    # =========================================================================
    print(f"\n=== Stage 3: Training GeoCueNet-Proj (Same-Category Geo-SupCon, {args.proj_epochs} epochs) ===", flush=True)
    cc_vocab = sorted({m["country"] for m in pilot_meta})
    cc_to_id = {c: i for i, c in enumerate(cc_vocab)}
    creator_vocab = sorted({m["attribution"] for m in pilot_meta})
    cr_to_id = {c: i for i, c in enumerate(creator_vocab)}

    x_all_t = torch.from_numpy(np.concatenate([p_dino.astype(np.float32), p_sc.astype(np.float32)], axis=-1))
    x_tr = x_all_t[tr_idx].to("cuda")
    c_tr = torch.tensor(tr_cats, dtype=torch.long, device="cuda")
    cc_tr = torch.tensor([cc_to_id[m["country"]] for m in tr_meta], dtype=torch.long, device="cuda")
    cr_tr = torch.tensor([cr_to_id[m["attribution"]] for m in tr_meta], dtype=torch.long, device="cuda")
    lat_tr = torch.tensor([math.radians(m["latitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")
    lon_tr = torch.tensor([math.radians(m["longitude"]) for m in tr_meta], dtype=torch.float32, device="cuda")

    proj = GeoCueProjector(in_dim=2304, out_dim=512, n_cats=len(cat_id_list), n_countries=len(cc_vocab), dropout=0.25).to("cuda")
    opt = torch.optim.AdamW(proj.parameters(), lr=8e-4, weight_decay=2e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.proj_epochs)
    rng_tr = random.Random(SEED)

    best_proj_state, best_proj_t1 = None, -1.0
    for ep in range(1, args.proj_epochs + 1):
        proj.train()
        batches = build_same_category_batches(tr_cats, batch_size=256, cats_per_batch=4, rng=rng_tr)
        ls_tot, ls_sc, ls_cc = [], [], []
        for b in batches:
            bi = torch.tensor(b, dtype=torch.long, device="cuda")
            opt.zero_grad(set_to_none=True)
            emb, cc_log, sc = proj(x_tr[bi], c_tr[bi])
            loss, lsc, lcc = same_category_geo_supcon_loss(emb, cc_log, c_tr[bi], cc_tr[bi], cr_tr[bi], lat_tr[bi], lon_tr[bi], sc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(proj.parameters(), 1.0)
            opt.step()
            ls_tot.append(float(loss.detach().item()))
            ls_sc.append(lsc)
            ls_cc.append(lcc)
        sched.step()
        if ep in (1, 10, 20, 30, args.proj_epochs):
            proj.eval()
            with torch.inference_mode():
                e_all, _, _ = proj(x_all_t.to("cuda"), torch.tensor(all_cats, dtype=torch.long, device="cuda"))
                e_np = e_all.cpu().numpy().astype(np.float32)
            vd, _ = knn_country_probs(e_np[va_idx], va_cats, va_creators, e_np[tr_idx], tr_cats, tr_ccs, tr_creators)
            vr = eval_per_category_val(va_meta, vd, cat_id_list)
            print(f"  [GeoCueNet-Proj ep {ep:2d}/{args.proj_epochs}] loss={np.mean(ls_tot):.3f} (supcon={np.mean(ls_sc):.3f}, cc={np.mean(ls_cc):.3f}) | Val20 Top1={vr['top1_pct']}%, Top5={vr['top5_pct']}%", flush=True)
            if vr["top1_pct"] > best_proj_t1:
                best_proj_t1 = vr["top1_pct"]
                best_proj_state = {k: v.detach().cpu().clone() for k, v in proj.state_dict().items()}

    proj.load_state_dict(best_proj_state)
    proj.eval()
    with torch.inference_mode():
        a2_p, a2_p_cc, _ = proj(x_all_t.to("cuda"), torch.tensor(all_cats, dtype=torch.long, device="cuda"))
        a2_p = a2_p.cpu().numpy().astype(np.float32)
        x_ah20 = torch.from_numpy(np.concatenate([ah20_dino.astype(np.float32), ah20_sc.astype(np.float32)], axis=-1)).to("cuda")
        a2_ah20, a2_ah20_cc, _ = proj(x_ah20, torch.tensor(ah20_cats, dtype=torch.long, device="cuda"))
        a2_ah20 = a2_ah20.cpu().numpy().astype(np.float32)
        x_mcq = torch.from_numpy(np.concatenate([mcq_dino.astype(np.float32), mcq_sc.astype(np.float32)], axis=-1)).to("cuda")
        a2_mcq, a2_mcq_cc, _ = proj(x_mcq, torch.tensor(mcq_cats, dtype=torch.long, device="cuda"))
        a2_mcq = a2_mcq.cpu().numpy().astype(np.float32)
        a2_mcq_aux = [
            {cc_vocab[j]: float(pr) for j, pr in enumerate(row)}
            for row in F.softmax(a2_mcq_cc, dim=-1).cpu().numpy()
        ]

    a2_va_d, _ = knn_country_probs(a2_p[va_idx], va_cats, va_creators, a2_p[tr_idx], tr_cats, tr_ccs, tr_creators)
    a2_val_res = eval_per_category_val(va_meta, a2_va_d, cat_id_list)
    a2_mcq_d, a2_mcq_matches = knn_country_probs(a2_mcq, mcq_cats, np.array([""] * len(mcq_meta)), a2_p, all_cats, all_ccs, all_creators)
    a2_mcq_knn_res, a2_mcq_knn_per = eval_ah66_isolated_mcq(ah_mcq_spec, a2_mcq_d, None, 0.0)
    a2_mcq_hyb_res, a2_mcq_hyb_per = eval_ah66_isolated_mcq(ah_mcq_spec, a2_mcq_d, a2_mcq_aux, 0.35)
    print(f"  [A2 GeoCueNet-Proj] Val20: Top1={a2_val_res['top1_pct']}%, Top5={a2_val_res['top5_pct']}% | AH66 MCQ kNN={a2_mcq_knn_res} | kNN+Aux={a2_mcq_hyb_res}", flush=True)

    # =========================================================================
    # STAGE 4: Train GeoCueNet-ViT (End-to-End Pixel Fine-Tuning of DINOv2-base Top-3 Blocks!)
    # =========================================================================
    print(f"\n=== Stage 4: End-to-End Pixel Fine-Tuning (DINOv2 Top-3 ViT Blocks + GeoCueProjector, {args.vit_epochs} epochs) ===", flush=True)
    # Freeze all DINOv2 except encoder layers 9, 10, 11 + layernorm
    for n, p in dino_model.named_parameters():
        p.requires_grad_(False)
        if any(f"layer.{k}." in n for k in (9, 10, 11)) or n.startswith("layernorm"):
            p.requires_grad_(True)
    vit_trainable = [p for p in dino_model.parameters() if p.requires_grad]
    print(f"  Unfrozen DINOv2 top-3 blocks trainable params: {sum(p.numel() for p in vit_trainable)/1e6:.2f}M", flush=True)

    proj_vit = GeoCueProjector(in_dim=2304, out_dim=512, n_cats=len(cat_id_list), n_countries=len(cc_vocab), dropout=0.25).to("cuda")
    proj_vit.load_state_dict(best_proj_state)
    opt_vit = torch.optim.AdamW([
        {"params": vit_trainable, "lr": 3e-5, "weight_decay": 1e-2},
        {"params": proj_vit.parameters(), "lr": 3e-4, "weight_decay": 2e-2},
    ])
    sched_vit = torch.optim.lr_scheduler.CosineAnnealingLR(opt_vit, T_max=args.vit_epochs)

    # Pre-build fast tensor normalization for 224x224 crops
    img_mean = torch.tensor(dino_proc.image_mean, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)
    img_std = torch.tensor(dino_proc.image_std, dtype=torch.float32, device="cuda").view(1, 3, 1, 1)

    def load_pixel_batch(global_indices, augment: bool):
        arrs = []
        for gi in global_indices:
            im = Image.open(io.BytesIO(pilot_jpegs[int(gi)])).convert("RGB")
            if augment:
                # Mild brightness/contrast jitter ONLY (NEVER horizontal flip!)
                im = ImageEnhance.Brightness(im).enhance(rng_tr.uniform(0.90, 1.10))
                im = ImageEnhance.Contrast(im).enhance(rng_tr.uniform(0.90, 1.10))
            arrs.append(np.asarray(im, dtype=np.uint8))
        t = torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to("cuda", non_blocking=True).float() / 255.0
        return (t - img_mean) / img_std

    sc_tr_t = torch.from_numpy(p_sc[tr_idx].astype(np.float32)).to("cuda")
    t_vit = time.monotonic()
    best_vit_t1 = -1.0
    best_vit_embs = None

    for ep in range(1, args.vit_epochs + 1):
        dino_model.train()
        proj_vit.train()
        batches = build_same_category_batches(tr_cats, batch_size=96, cats_per_batch=3, rng=rng_tr)
        ls_tot = []
        for b in batches:
            bi_local = torch.tensor(b, dtype=torch.long, device="cuda")
            bi_global = tr_idx[b]
            pix = load_pixel_batch(bi_global, augment=True)
            opt_vit.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_out = dino_model(pixel_values=pix).last_hidden_state
                cls_tok = F.normalize(d_out[:, 0, :].float(), dim=-1)
                patch_m = F.normalize(d_out[:, 1:, :].mean(dim=1).float(), dim=-1)
                d_feat = F.normalize(torch.cat([cls_tok, patch_m], dim=-1), dim=-1)
                x_cat = torch.cat([d_feat, sc_tr_t[bi_local]], dim=-1)
                emb, cc_log, sc = proj_vit(x_cat, c_tr[bi_local])
                loss, _, _ = same_category_geo_supcon_loss(emb, cc_log, c_tr[bi_local], cc_tr[bi_local], cr_tr[bi_local], lat_tr[bi_local], lon_tr[bi_local], sc)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(vit_trainable) + list(proj_vit.parameters()), 1.0)
            opt_vit.step()
            ls_tot.append(float(loss.detach().item()))
        sched_vit.step()

        if ep in (1, 5, args.vit_epochs):
            dino_model.eval()
            proj_vit.eval()
            def _encode_vit(jpegs, sc_feats, cats_arr):
                embs_l, aux_l = [], []
                with torch.inference_mode():
                    for s in range(0, len(jpegs), 128):
                        arrs = [np.asarray(Image.open(io.BytesIO(jb)).convert("RGB"), dtype=np.uint8) for jb in jpegs[s:s + 128]]
                        pix = (torch.from_numpy(np.stack(arrs, axis=0)).permute(0, 3, 1, 2).to("cuda").float() / 255.0 - img_mean) / img_std
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                            d_out = dino_model(pixel_values=pix).last_hidden_state
                            d_feat = F.normalize(torch.cat([
                                F.normalize(d_out[:, 0, :].float(), dim=-1),
                                F.normalize(d_out[:, 1:, :].mean(dim=1).float(), dim=-1),
                            ], dim=-1), dim=-1)
                            x_c = torch.cat([d_feat, torch.from_numpy(sc_feats[s:s + 128].astype(np.float32)).to("cuda")], dim=-1)
                            e, ccl, _ = proj_vit(x_c, torch.tensor(cats_arr[s:s + 128], dtype=torch.long, device="cuda"))
                        embs_l.append(e.cpu().numpy().astype(np.float32))
                        aux_l.append(F.softmax(ccl.float(), dim=-1).cpu().numpy())
                return np.concatenate(embs_l, axis=0), np.concatenate(aux_l, axis=0)

            e_p_v, _ = _encode_vit(pilot_jpegs, p_sc, all_cats)
            vd, _ = knn_country_probs(e_p_v[va_idx], va_cats, va_creators, e_p_v[tr_idx], tr_cats, tr_ccs, tr_creators)
            vr = eval_per_category_val(va_meta, vd, cat_id_list)
            print(f"  [GeoCueNet-ViT ep {ep:2d}/{args.vit_epochs}] loss={np.mean(ls_tot):.3f} | Val20 Top1={vr['top1_pct']}%, Top5={vr['top5_pct']}% | elapsed={(time.monotonic()-t_vit)/60:.1f}m", flush=True)
            if vr["top1_pct"] > best_vit_t1:
                best_vit_t1 = vr["top1_pct"]
                e_ah20_v, aux_ah20_v = _encode_vit(ah20_jpegs, ah20_sc, ah20_cats)
                e_mcq_v, aux_mcq_v = _encode_vit(mcq_jpegs, mcq_sc, mcq_cats)
                best_vit_embs = (e_p_v, e_ah20_v, aux_ah20_v, e_mcq_v, aux_mcq_v, vr)

    a3_p, a3_ah20, a3_ah20_aux_arr, a3_mcq, a3_mcq_aux_arr, a3_val_res = best_vit_embs
    a3_mcq_aux = [{cc_vocab[j]: float(pr) for j, pr in enumerate(row)} for row in a3_mcq_aux_arr]
    a3_mcq_d, a3_mcq_matches = knn_country_probs(a3_mcq, mcq_cats, np.array([""] * len(mcq_meta)), a3_p, all_cats, all_ccs, all_creators)
    a3_mcq_knn_res, a3_mcq_knn_per = eval_ah66_isolated_mcq(ah_mcq_spec, a3_mcq_d, None, 0.0)
    a3_mcq_hyb_res, a3_mcq_hyb_per = eval_ah66_isolated_mcq(ah_mcq_spec, a3_mcq_d, a3_mcq_aux, 0.35)
    print(f"  [A3 GeoCueNet-ViT BEST] Val20: Top1={a3_val_res['top1_pct']}%, Top5={a3_val_res['top5_pct']}% | AH66 MCQ kNN={a3_mcq_knn_res} | kNN+Aux={a3_mcq_hyb_res}", flush=True)

    # Also compute 20-cue author_holdout_66 kNN retrieval for A1, A2, A3 (for local KDE fusion on Mac!)
    a1_ah20 = norm_concat(ah20_dino, ah20_sc, 1.0, 1.0)
    a1_ah20_d, _ = knn_country_probs(a1_ah20, ah20_cats, np.array([""] * len(ah20_meta)), a1_p, all_cats, all_ccs, all_creators)
    a2_ah20_d, a2_ah20_matches = knn_country_probs(a2_ah20, ah20_cats, np.array([""] * len(ah20_meta)), a2_p, all_cats, all_ccs, all_creators)
    a3_ah20_d, a3_ah20_matches = knn_country_probs(a3_ah20, ah20_cats, np.array([""] * len(ah20_meta)), a3_p, all_cats, all_ccs, all_creators)

    # Save visual retrieval showcase thumbnails (top 24 diverse ah20 queries + their top-3 retrieved pilot crops!)
    showcase_dir = args.output_dir / "showcase_thumbs"
    showcase_dir.mkdir(exist_ok=True)
    showcase_records = []
    seen_cats_show = Counter()
    for qi, (m, matches) in enumerate(zip(ah20_meta, a3_ah20_matches)):
        if len(showcase_records) >= 24:
            break
        if seen_cats_show[m["cat_id"]] >= 2 or not matches:
            continue
        seen_cats_show[m["cat_id"]] += 1
        q_fn = f"q_{qi:03d}_{m['cat_id']}_{m['country']}.jpg"
        (showcase_dir / q_fn).write_bytes(ah20_jpegs[qi])
        m_recs = []
        for rank_i, (gi, sim, gcc) in enumerate(matches[:3]):
            m_fn = f"q_{qi:03d}_m{rank_i}_{pilot_meta[gi]['cat_id']}_{gcc}.jpg"
            (showcase_dir / m_fn).write_bytes(pilot_jpegs[gi])
            m_recs.append({"file": m_fn, "country": gcc, "sim": round(sim, 3), "cat_id": pilot_meta[gi]["cat_id"], "id": pilot_meta[gi]["id"]})
        showcase_records.append({"query_file": q_fn, **m, "top3": m_recs})

    # Export compact NPZ embeddings & metadata for 100% zero-GPU local KDE fusion & analysis on Mac!
    np.savez_compressed(
        args.output_dir / "pilot_embeddings.npz",
        a2_pilot=a2_p.astype(np.float16),
        a2_ah20=a2_ah20.astype(np.float16),
        a2_mcq=a2_mcq.astype(np.float16),
        a3_pilot=a3_p.astype(np.float16),
        a3_ah20=a3_ah20.astype(np.float16),
        a3_mcq=a3_mcq.astype(np.float16),
        a3_ah20_aux=a3_ah20_aux_arr.astype(np.float16),
        a3_mcq_aux=a3_mcq_aux_arr.astype(np.float16),
    )
    (args.output_dir / "pilot_crops_meta.jsonl").write_text("".join(json.dumps(m) + "\n" for m in pilot_meta), encoding="utf-8")
    (args.output_dir / "ah20_crops_meta.jsonl").write_text(
        "".join(json.dumps({**m, "a1_cc_probs": d1, "a2_cc_probs": d2, "a3_cc_probs": d3}) + "\n" for m, d1, d2, d3 in zip(ah20_meta, a1_ah20_d, a2_ah20_d, a3_ah20_d)),
        encoding="utf-8",
    )
    (args.output_dir / "ah66_mcq_geocuenet_preds.json").write_text(
        json.dumps({"a1": a1_mcq_per, "a2_knn": a2_mcq_knn_per, "a2_hyb": a2_mcq_hyb_per, "a3_knn": a3_mcq_knn_per, "a3_hyb": a3_mcq_hyb_per}, indent=2),
        encoding="utf-8",
    )
    (args.output_dir / "showcase_records.json").write_text(json.dumps(showcase_records, indent=2), encoding="utf-8")
    (args.output_dir / "cc_vocab.json").write_text(json.dumps(cc_vocab), encoding="utf-8")

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_min": round((time.monotonic() - t_global) / 60.0, 2),
        "n_images": len(manifest),
        "n_pilot_crops": len(pilot_meta),
        "n_train_crops": int(len(tr_idx)),
        "n_val_crops": int(len(va_idx)),
        "n_ah20_crops": len(ah20_meta),
        "cat_counts": dict(cat_dist),
        "A0_frozen_streetclip": {"val20": a0_val_res, "ah66_mcq": a0_mcq_res},
        "A1_frozen_dino_sc": {"val20": a1_val_res, "ah66_mcq": a1_mcq_res},
        "A2_geocuenet_proj": {"val20": a2_val_res, "ah66_mcq_knn": a2_mcq_knn_res, "ah66_mcq_hyb": a2_mcq_hyb_res},
        "A3_geocuenet_vit": {"val20": a3_val_res, "ah66_mcq_knn": a3_mcq_knn_res, "ah66_mcq_hyb": a3_mcq_hyb_res},
    }
    (args.output_dir / "pilot_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\nCompleted GeoCueNet 20-Cue Pilot in {summary['elapsed_min']} min!", flush=True)


if __name__ == "__main__":
    main()
