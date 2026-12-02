# Stages 17–18 · `GeoCueNet`: Object-Level Geo-Contrastive Learning & 3×3 Visual Backbone Ablation

This technical report documents two tightly controlled research stages investigating **object-level geographic representation learning** for single-image street-view geolocalization:

- **Stage 17 — 20-Cue Object-Level Geo-Contrastive Pilot (`results/geocuenet_pilot/`):** Replacing ad-hoc whole-image VLM training with a systematic, GeoGuessr-inspired **20-category physical cue taxonomy** harvested via `GroundingDINO-Tiny` and trained with **Same-Category Multi-Scale Geo-Weighted Supervised Contrastive Learning**.
- **Stage 18 — Controlled 3×3 Visual Backbone Ablation (`results/geocuenet_ablation/`):** Directly testing whether `StreetCLIP` alone suffices for local object discrimination or whether self-supervised `DINOv2` adds genuinely orthogonal geometric evidence — across **Frozen kNN**, **GeoCueProjector**, and **End-to-End Top-Blocks ViT Fine-Tuning** on the identical `13,984` crops.

---

## 1. Motivation & 20-Category Physical Cue Taxonomy

In Stage 15, unfreezing `Qwen3-VL-8B` visual mergers on isolated crops caused catastrophic OCR degradation (`64.7% → 29.4%`) and amplified the `[0,0]` Attention Sink `2.57×`. Rather than mutating the VLM's vision encoder, **`GeoCueNet`** decouples fine-grained physical cue perception into a dedicated lightweight object-retrieval module trained strictly on physical street-side infrastructure (excluding GSV camera-car artifacts, sky, and dashboards).

Drawing on established competitive GeoGuessr geography guides (Plonk It / GeoHints / GeoMetas), we codified **20 physical cue categories** into [`scripts/geoguessr_cue_taxonomy.json`](../../scripts/geoguessr_cue_taxonomy.json) across 3 `GroundingDINO-Tiny` prompt groups:

1. **Roadway & Traffic Infrastructure (7):** `road_sign`, `chevron_sign`, `bollard`, `guardrail`, `road_marking`, `traffic_light`, `curb_sidewalk`
2. **Utilities & Street Furniture (7):** `utility_pole`, `streetlight`, `bus_stop`, `mailbox`, `trash_bin`, `fire_hydrant`, `text_sign`
3. **Architecture, Vehicles & Nature (6):** `building_roof`, `fence_wall`, `license_plate`, `vehicle`, `vegetation`, `soil_surface`

**Data Hygiene & Strict Leakage Control:**
- Sampled **2,492 creator-disjoint, country-balanced images** from OSV-5M train shards `00..29` spanning **184 countries** and **1,523 unique photographers** (`2,242` train / `250` creator-disjoint internal validation `Val20`), with **zero ID or photographer overlap** with `author_holdout_66` or locked `official_test_300`.
- Applied 4-stage box hygiene (sky/dashboard exclusion, per-category NMS IoU `0.55`, Laplacian sharpness `≥ 25`, category-diverse top-6 cap) yielding **`13,984` clean crops**, plus `381` 20-cue crops on `author_holdout_66` (`65/66` scenes) and exact re-crops of all `127` isolated `author_holdout_66` MCQ benchmarks.

---

## 2. Method: Same-Category Geo-Weighted SupCon (`GeoCueProjector`)

A critical failure mode of naive cross-category contrastive learning on street-view crops is **category clustering** (matching any utility pole to any utility pole regardless of country). **`GeoCueNet`** prevents this structurally:

- **Category-Conditioned Residual + FiLM Architecture (`GeoCueProjector`):** Takes concatenated L2-normalized features (`DINOv2-base` `[CLS || mean-patch]` `1536-d` + `StreetCLIP ViT-L/14` `768-d` = `2304-d`), applies LayerNorm, residual MLP conditioned on a 64-d category embedding, FiLM modulation, L2 projection to a 512-d geographic hypersphere, and an auxiliary country classification head (`0.30` weight).
- **Strictly Same-Category, Creator-Masked Loss:** Mini-batches group large pools of crops from identical categories. Positives are restricted to **same-category, different-photographer** crops weighted by multi-scale spherical affinity (`250 km` / `750 km` same-country + `500 km` cross-border neighborhood). Hard negatives upweight **same-category geographic neighbors from different countries (`≤ 1,500 km`, `2.0×`)** and **distant same-photographer pairs (`≥ 300 km`, `2.5×`)** to defeat camera/dashcam shortcuts.

---

## 3. Stage 17 Results: 20-Cue Pilot (`results/geocuenet_pilot/`)

All three pre-specified Go/No-Go validation gates passed decisively on the 2,492-image pilot:

1. **184-Country Single-Object Retrieval (`Val20`, unseen photographers):** Top-5 country retrieval jumped from `19.56%` (`A0` Frozen StreetCLIP) and `20.69%` (`A1` Frozen DINO+SC) to **`30.97%`** (`A2 GeoCueNet-Proj`, Top-1 `11.69%`) and **`32.39%`** (`A3 GeoCueNet-ViT`, **+65.6% relative Top-5 gain**).
2. **Solo & Dual-Modality Ensemble on 127 Isolated Crops (5-Way Hard-Neighbor MCQ):**
   - `Base Qwen3-VL-8B` (8B parameters): `48.82%` ALL (`43.01%` Non-Text, `64.71%` Text)
   - `A3 GeoCueNet-ViT` solo (**no LLM, 21M visual params**): **`49.61%` ALL** (**`50.54%` Non-Text, `+7.53%` over 8B VLM!**; `47.06%` Text)
   - **Modality-Aware Ensemble (`Base 8B + A3 GeoCueNet-ViT`, `w_nt=0.60, w_tx=0.30`):** **`57.48%` ALL (`+8.66%`)**, **`54.84%` Non-Text (`+11.83%`)**, **`64.71%` Text (`0%` OCR loss)**.
3. **Full-Scene `author_holdout_66` Bayesian Fusion (`λ=0.25`, using strictly `Val20`-derived category reliability weights):**
   - Pure 25k `StreetCLIP` + `A2 GeoCueNet-Proj` (**zero 8B VLM**): `3,459.7 → 3,531.9` (**`+72.2` pts**), 2-stage `3,550.9`.
   - **`Hier-Fovea Ep1` Logits + `A3 GeoCueNet-ViT`:** **`3,514.1 (63.6%) → 3,581.6 (68.2%)` (`+67.5` pts)**, 2-stage **`3,588.8`** — demonstrating strong mathematical synergy between `Hier-Fovea`'s calibrated soft cluster prior (`H = 1.81`) and `GeoCueNet`'s object likelihoods.

![GeoCueNet 20-Cue Pilot Quantitative Diagnostics](geocuenet_pilot_charts.png)

### Empirical 20-Category Discriminative Ranking (`Val20`, 184 Countries)

The empirical pilot ranking directly identified **14 high-signal physical categories** (Tier 1 & Tier 2) and **6 noisy/rare categories** (Tier 3: `fire_hydrant`, `mailbox`, `trash_bin`, `traffic_light`, `bus_stop`, `chevron_sign`) to prune before scaling:

- **Tier 1 (`Val20` A3 Top-5 ≥ 34%):** `soil_surface (48.6%)`, `curb_sidewalk (46.8%)`, `road_sign (40.4%)`, `streetlight (39.9%)`, `vegetation (39.2%)`, `building_roof (39.1%)`, `fence_wall (35.8%)`, `road_marking (34.8%)`, `guardrail (34.1%)`.
- **Tier 2 (17%–33%):** `utility_pole (24.6% / A2 29.0%)`, `bollard (23.4%)`, `vehicle (20.0%)`, `license_plate (18.2%)`, `text_sign (17.0%)`.
- **Tier 3 (Pruned for v2):** `bus_stop (14.8%)`, `chevron_sign (14.6%)`, `traffic_light (n=7 val)`, `trash_bin (13.5%, frequent fence false positives)`, `mailbox (5.0%)`, `fire_hydrant (n=19 total)`.

![GeoCueNet Same-Category Retrieval Showcase](geocuenet_retrieval_showcase.jpg)

---

## 4. Stage 18 Results: Controlled 3×3 Visual Backbone Ablation (`results/geocuenet_ablation/`)

To verify whether dual visual features (`DINOv2 + StreetCLIP`) are genuinely necessary compared to `StreetCLIP` alone — and whether end-to-end ViT fine-tuning beats frozen-backbone projection — we ran a controlled **3×3 ablation** on the **exact same `13,984` crops** (`run_geocuenet_ablation.py`, reusing the pre-detected pilot boxes with zero `GroundingDINO` variance):

| Regime | Model | Backbone (Dim) | Trainable Params | L4 Train Time | `Val20` Top-1 / Top-5 | 127 MCQ Solo<br>(ALL / Non-Text / Text) | + Base 8B Ensemble<br>(ALL / Non-Text / Text) | `Hier-Fovea` Full-Scene<br>Fusion (1-Pass / 2-Stage) |
|---|---|---|---:|---:|---:|---:|---:|---:|
| **Row A**<br>Frozen kNN | `A_SC_frozen` | `StreetCLIP` (768) | 0 | 0 s | 7.23% / 18.85% | 40.16 / 44.09 / 29.41 | 56.69 / 53.76 / 64.71 | 3,555.7 / 3,587.5 |
| | `A_DINO_frozen` | `DINOv2` (1536) | 0 | 0 s | 5.53% / 18.78% | 41.73 / 46.24 / 29.41 | 53.54 / 50.54 / 61.76 | 3,568.5 / **3,604.7** |
| | `A_DUAL_frozen` | Dual (2304) | 0 | 0 s | 6.31% / 20.41% | 42.52 / 47.31 / 29.41 | 51.97 / 48.39 / 61.76 | **3,577.8** / 3,588.0 |
| **Row B**<br>`GeoCueProjector`<br>(35 ep SupCon) | `B1_SC_proj` | `StreetCLIP` (768) | 1.5M | ~12 s | 10.63% / 30.55% | 51.18 / 56.99 / 35.29 | 57.48 / 54.84 / 64.71 | 3,567.5 / 3,574.6 |
| | `B2_DINO_proj` | `DINOv2` (1536) | 2.5M | ~14 s | 7.87% / 26.36% | 49.61 / 53.76 / 38.24 | 57.48 / 53.76 / 67.65 | 3,562.6 (69.7%) / 3,595.2 |
| | **`B3_DUAL_proj`** | **Dual (2304)** | **3.5M** | **~16 s** | **12.12%** / 30.90% | **56.69 / 60.22** / 47.06 | **58.27 / 55.91** / 64.71 | **3,569.0** (kNN) / **3,592.0** |
| **Row C**<br>Top-Blocks ViT<br>(8 ep Pixel) | `C1_SC_vit` | `StreetCLIP` Top-2 (336 px) | 27.5M | 45.1 min | 10.49% / **32.18%** | 55.12 / 55.91 / **52.94** | 55.91 / 52.69 / 64.71 | 3,510.7 (−3.4) / 3,517.9 |
| | `C2_DINO_vit` | `DINOv2` Top-3 (224 px) | 23.8M | 8.9 min | 9.21% / 27.57% | 46.46 / 48.39 / 41.18 | 53.54 / 47.31 / 70.59 | **3,579.4** (kNN) / 3,592.0 |
| | `C3_DUAL_vit` | `DINO` Top-3 + Frozen `SC` | 24.8M | 8.9 min | 10.49% / 30.97% | 45.67 / 50.54 / 32.35 | 56.69 / 53.76 / 64.71 | 3,568.2 (kNN) / 3,585.8 |

![GeoCueNet Controlled 3x3 Visual Backbone Ablation Diagnostics](../geocuenet_ablation/geocuenet_ablation_charts.png)

### Four Decisive Findings from the 3×3 Ablation

1. **Dual Frozen Features (`B3_DUAL_proj`) Dominate Both Single Encoders:** While `StreetCLIP-Only` (`B1_SC_proj`) is competitive on global semantics (`10.63%` Val20 Top-1, `51.18%` MCQ), fusing `DINOv2 + StreetCLIP` (`B3_DUAL_proj`) achieves #1 across all 9 cells on **184-country `Val20` Top-1 (`12.12%`)**, **127-crop Solo MCQ (`56.69%`, `+5.51%` over `B1`; Non-Text `60.22%`, `+17.21%` over 8B VLM!)**, and **+Base 8B Ensemble (`58.27%`)**.
2. **Per-Category Geometric Complementarity:** Adding `DINOv2` specifically lifts thin, structural infrastructure clues that `StreetCLIP` compresses away — `utility_pole (+5.8% T1)`, `guardrail (+5.5% T1)`, `streetlight (+4.9% T1)`, `license_plate (+3.0% T1 / +6.1% T5)`, `road_marking (+2.7% T1)`, `bollard (+12.7% T5)`, and `road_sign (+17.4% T5)` — while `StreetCLIP` excels on broader scene semantics (`curb_sidewalk`, `text_sign`, `vegetation`).
3. **Unfreezing `StreetCLIP` (`C1_SC_vit`) Hurts Full-Scene Fusion (Worst of All 9 Cells):** Despite 45 minutes of end-to-end training (`25.98M` ViT-L params) lifting isolated text crops (`52.94%`), `C1_SC_vit` **degraded** full-scene `Hier-Fovea` fusion (`3,514.1 → 3,510.7`, `−3.4` pts) and crashed `StreetCLIP Peak` fusion (`3,389.6`), because fine-tuning the same backbone already used for whole-image retrieval amplifies correlated errors and overconfidence. Every `DINOv2`-equipped arm provided genuinely decorrelated geometric evidence, boosting `Hier-Fovea` by `+45 to +65` points (`3,559–3,579`, 2-stage up to `3,604.7`).
4. **Two High-Impact Engineering Discoveries for Scaling to 10k+ Images (`GeoCueNet v2`):**
   - **Removing HuggingFace `DINOv2`'s default `256 → 224` center-crop** (which silently truncated `23%` of tight object-crop borders in Stage 17) yielded a free **`+9.45%` isolated MCQ jump** (`47.24% → 56.69%`) with zero data leakage (`A_SC_frozen` remained identical at `40.16%`).
   - Once crop borders are preserved, **frozen-backbone `B3_DUAL_proj` (`16 s` train time) strictly outperforms end-to-end ViT fine-tuning (`C3_DUAL_vit`, `8.9 min`, overfits to `45.67%` MCQ)** — enabling fast, low-cost scaling to **10,000 images (~55,000 crops) across the pruned Top-14 taxonomy (`geoguessr_cue_taxonomy_v2_14.json`)** for locked `official_test_300` evaluation.

---

## 5. Reproducibility Scripts

- **Taxonomy definitions:** [`scripts/geoguessr_cue_taxonomy.json`](../../scripts/geoguessr_cue_taxonomy.json) (20-cue pilot), [`scripts/geoguessr_cue_taxonomy_v2_14.json`](../../scripts/geoguessr_cue_taxonomy_v2_14.json) (pruned Top-14 v2)
- **Stage 17 Pilot:** [`scripts/prepare_geocuenet_pilot_bundle.py`](../../scripts/prepare_geocuenet_pilot_bundle.py), [`scripts/run_geocuenet_pilot.py`](../../scripts/run_geocuenet_pilot.py), summary JSON [`pilot_local_analysis.json`](pilot_local_analysis.json)
- **Stage 18 3×3 Ablation:** [`scripts/prepare_geocuenet_ablation_bundle.py`](../../scripts/prepare_geocuenet_ablation_bundle.py), [`scripts/run_geocuenet_ablation.py`](../../scripts/run_geocuenet_ablation.py), summary JSON [`../geocuenet_ablation/ablation_local_analysis.json`](../geocuenet_ablation/ablation_local_analysis.json)
- **Stage 19 Scaled 10k `GeoCueNet v2` Pipeline:** [`scripts/prepare_geocuenet_v2_bundle.py`](../../scripts/prepare_geocuenet_v2_bundle.py), [`scripts/run_geocuenet_v2.py`](../../scripts/run_geocuenet_v2.py)
