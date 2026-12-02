# Stage 19 · `GeoCueNet v2`: 10k Scaling Law, Bayes Bank-Prior Debiasing & the Orthogonality Principle on `official_test_300`

Building directly on the Stage 18 3×3 visual backbone ablation — which proved that frozen uncropped dual features (`DINOv2-base` + `StreetCLIP`) with a lightweight residual+FiLM projector (`B3_DUAL_proj`) strictly outperform end-to-end ViT fine-tuning at `180×` lower training cost — Stage 19 scales **`GeoCueNet`** to **10,000 creator-disjoint images** across the **pruned Top-14 physical cue taxonomy** ([`scripts/geoguessr_cue_taxonomy_v2_14.json`](../../scripts/geoguessr_cue_taxonomy_v2_14.json)) and evaluates full-scene fusion on **`official_test_300`** (300 unseen photographers across 147 uniformly stratified countries).

---

## 1. 10k-Scale Harvest & Efficiency (`31.3 min` End-to-End on A100-40GB)

- **Sampling & Strict Disjointness:** Sampled **10,000 globally balanced images** from OSV-5M train shards `00..74` spanning **203 countries** (`142/147` of `official_test_300` countries covered) and **2,969 unique photographers**, split strictly creator-disjoint into `8,997` train / `1,003` internal validation (`Val14`), with **zero ID or photographer overlap** with `author_holdout_66` or `official_test_300`.
- **Pruned Top-14 Taxonomy (2 Fast `GroundingDINO-Tiny` Groups):** Dropped the 6 noisy/rare Tier-3 pilot classes (`fire_hydrant`, `mailbox`, `trash_bin`, `traffic_light`, `bus_stop`, `chevron_sign`), retaining 14 high-signal physical cues (`7 + 7`).
- **Harvest Yield & Coverage:**
  - 10k Bank: **`56,582` clean object crops** across **202 countries** (`fence_wall: 8,283`, `vegetation: 6,443`, `streetlight: 5,755`, `utility_pole: 5,508`, `road_marking: 4,987`, `vehicle: 3,901`, `building_roof: 3,517`, `license_plate: 3,438`, `text_sign: 3,430`, `guardrail: 3,373`, `soil_surface: 2,483`, `road_sign: 2,477`, `bollard: 1,791`, `curb_sidewalk: 1,196`).
  - Eval Coverage: **`author_holdout_66` `66/66 (100%)`** (`372` crops) and **`official_test_300` `299/300 (99.7%)`** (`1,708` crops).
- **Engineering Throughput:** Per-shard pipelined harvest + instant GPU uncropped `DINOv2-base` (`224×224`, `1536-d`) & GPU-bicubic `StreetCLIP` (`336×336`, `768-d`) extraction + rolling shard checkpoints + GPU batched creator-masked kNN completed the entire 10k harvest + 3-seed `B3_DUAL_ens3_10k` (`hidden=1024`, `40` epochs, `42 s/seed`) + `B1_SC_proj_10k` + `B2_DINO_proj_10k` training in **`31.33` minutes** on Colab A100-40GB.

---

## 2. Standalone Scaling Law (`Val14` & 127 Isolated Hard-Neighbor MCQ)

Scaling from `2.5k` (`13,984` crops) to **`10k` (`56,582` crops)** produced dramatic, monotonic gains across every standalone local-cue benchmark:

| Model (`10k` Bank, 56,582 Crops) | `Val14` Top-1 / Top-5<br>(202 Countries, Unseen Creators) | 127 Isolated MCQ Solo<br>(ALL / Non-Text / Text) | + `Base Qwen3-VL-8B`<br>(ALL / Non-Text / Text) | + `Hier-Fovea Ep1`<br>(ALL / Non-Text / Text) |
|---|---:|---:|---:|---:|
| `Base Qwen3-VL-8B` (8,000M VLM Reference) | — | 48.82 / 43.01 / 64.71 | 48.82 / 43.01 / 64.71 | — |
| `A_SC_frozen_10k` (Frozen `StreetCLIP`) | 11.25% / 25.79% | 51.97 / 53.76 / 47.06 | 54.33 / 51.61 / 61.76 | 53.54 / 50.54 / 61.76 |
| `A_DINO_frozen_10k` (Frozen `DINOv2`) | 9.77% / 23.92% | 51.18 / 53.76 / 44.12 | 51.97 / 47.31 / 64.71 | 57.48 / 54.84 / 64.71 |
| `A_DUAL_frozen_10k` (Frozen Dual) | 11.50% / 26.97% | 51.18 / 56.99 / 35.29 | 55.12 / 51.61 / 64.71 | 56.69 / 55.91 / 58.82 |
| `B1_SC_proj_10k` (`StreetCLIP`-Only Proj) | 16.32% / 35.55% | 52.76 / 58.06 / 38.24 | 54.33 / 49.46 / 67.65 | 58.27 / 56.99 / 61.76 |
| `B2_DINO_proj_10k` (`DINOv2`-Only Proj) | 12.85% / 33.11% | 54.33 / 54.84 / 52.94 | 55.12 / 50.54 / 67.65 | **59.84** / 56.99 / **67.65** |
| `B3_DUAL_s0_10k` (Dual Single Seed) | 17.02% / 38.09% | 58.27 / 59.14 / 55.88 | 56.69 / 52.69 / 67.65 | 55.91 / 52.69 / 64.71 |
| **`B3_DUAL_ens3_10k` (Dual 3-Seed Ens)** | **17.92% / 39.09%** | **59.06 / 59.14 / 58.82** | **59.84 / 56.99 / 67.65** | 58.27 / 55.91 / 64.71 |

- **202-Country Single-Object Retrieval:** `B3_DUAL_ens3_10k` jumped **`+5.80%` Top-1** (`12.12% → 17.92%`) and **`+8.19%` Top-5** (`30.90% → 39.09%`; `39.85%` at `k=75`) over the 2.5k pilot, outperforming `B1_SC_proj_10k` on **12 of 14 categories** (`utility_pole +8.5%`, `bollard +8.3%`, `building_roof +7.0%`, `streetlight +5.0%`, `vehicle +3.9%`, `soil_surface +3.6%`, `license_plate +3.6%`). Top individual single-crop Top-5 accuracies across 202 countries: `road_marking (55.8%, 32.3% Top-1!)`, `fence_wall (49.7%)`, `soil_surface (47.3%)`, `vegetation (41.6%)`, `vehicle (38.6%)`, `utility_pole (37.9%)`, `guardrail (37.1%)`, `streetlight (37.0%)`.
- **127 Isolated Crops MCQ:** With **only 10.5M projector parameters and zero LLM/OCR**, `B3_DUAL_ens3_10k` scored **`59.06%`** solo — beating 8B `Qwen3-VL-8B` (`48.82%`) by **`+10.24%`** (`+16.13%` on Non-Text, and closing to `58.82%` on Text!) and beating 10k `StreetCLIP-Only` (`52.76%`) by **`+6.30%`**.
- **`author_holdout_66` Full-Scene Dev Fusion:** Fusing `B3_DUAL_ens3_10k` onto `Hier-Fovea Ep1` lifted 1-pass GeoScore from `3,477.1 → 3,582.4` (**`+105.3` pts**, **`74.2%` country accuracy** at `λ=0.35`, locking `α*=0.25, λ*=0.50` strictly on `author_holdout_66`).

---

## 3. Full-Scene Showdown on `official_test_300`: Un-Debiased Pitfall, Bayes' Rule Fix & the Orthogonality Principle

Evaluating full-scene fusion on the 147-country uniformly stratified `official_test_300` benchmark uncovered two critical, generalizable statistical principles:

1. **Pitfall #1 — Naive Un-Debiased Fusion (Strictly Pre-Locked `α*=0.25, λ*=0.50`):**
   Adding the raw bank posterior `log P_bank(c | x)` to `Hier-Fovea` **regressed** `official_test_300` from `2,971.8 / 2,991.7` down to **`2,951.9` 1-pass / `2,970.2` 2-stage (`−19.9 / −21.5` pts)**. Flip-by-flip forensic auditing traced this directly to two concrete bugs:
   - **Bank-Prior Imbalance (`π_bank` bias):** Raw `P_bank(c | x) ∝ P(x | c) · π_bank(c)` heavily penalized long-tail countries with sparse bank coverage (`BQ: 0 imgs`, `GW: 7 imgs`) whenever competing against well-sampled countries (`DO: 30 imgs`, `ML: 77 imgs`, `TH: 142 imgs`), losing `−3,787` points on just two rare-country flips.
   - **Greedy vs. Logit Tie Discontinuity:** On `6/300` images where `Hier-Fovea`'s greedy selection disagreed with `argmax(cluster_probs)`, forcing `λ > 0` flipped `911041443008277` (`GT`: `MX 427 km → TH 16,216 km`, `−3,755` pts) at `λ = 0+`.
2. **First-Principles Fix — Bayes' Rule Likelihood Ratio (`P_bank(c | x) / π_bank(c)^0.8`, Abstaining When `< 10` Bank Images):**
   Keeping the **exact same locked `(α*=0.25, λ*=0.50)`** from `author_holdout_66` and correcting only the Bayesian likelihood ratio + greedy continuity lifted **all three 10k backbones past 3,000 two-stage GeoScore and below 500 km median error** for the first time on 147-country `official_test_300`!
3. **Principle #2 — The Orthogonality Principle ("Best Standalone ≠ Best Ensemble Partner"):**
   Directly measuring error correlation on the `143` `official_test_300` scenes where whole-image 25k `StreetCLIP` Rank-1 was **wrong**:
   - `B1_SC_proj_10k` (`StreetCLIP`-Only) agreed with `StreetCLIP`'s wrong country **`55/143 (38.5%)`** of the time.
   - `B3_DUAL_ens3_10k` (Dual) agreed **`42/143 (29.4%)`** of the time.
   - **`B2_DINO_proj_10k` (Pure Self-Supervised `DINOv2`)** agreed only **`35/143 (24.5%)`** of the time — **`14.0%` lower error correlation!**

   Consequently, while `B3_DUAL_ens3_10k` dominates standalone local-cue classification (`59.06%` vs `54.33%`), **pure orthogonal `B2_DINO_proj_10k` achieves the strongest full-scene fusion onto `Hier-Fovea` (which already uses 25k `StreetCLIP` KDE)**:

| System on `official_test_300` (300 Unseen Creators, 147 Countries) | Protocol | 1-Pass Score | 2-Stage Score | Country Acc (1p/2s) | Median Error (1p/2s) | ≤ 200 / ≤ 750 km (2s) | H2H vs. 5M `osv5m` |
|---|---|---:|---:|---:|---:|---:|---:|
| `osv5m/baseline` (5M Official Reference) | Official | 2,590.1 | — | 41.3% | 804.4 km | 82 / 147 | Baseline |
| Pure 25k `StreetCLIP` Retrieval (Stage 11) | Locked | 2,907.5 | — | 48.0% | 570.3 km | 73 / 174 | 166–131–3 |
| **Stage 16 `Hier-Fovea Ep1` (`WhereOnEarth-VL v2`)** | **Locked** | **2,971.8** | **2,991.7** | 48.7% / 48.7% | 534.6 / 514.5 km | 77 / 180 (60.0%) | 174–123–3 |
| `Hier-Fovea` + `B3_DUAL_ens3_10k` (Naive Un-Debiased) | Pre-Locked (buggy prior) | 2,951.9 (−19.9) | 2,970.2 (−21.5) | 48.7% / 48.3% | 544.2 / 525.1 km | 75 / 176 | 176–121–3 |
| `Hier-Fovea` + `B3_DUAL_ens3_10k` (Bayes-Debiased) | Post-Audit Bayes Fix | 2,974.0 (+2.1) | **3,000.3 (+8.6)** | 48.7% / 48.7% | 510.3 / **487.8 km** | 77 / 181 (60.3%) | 175–122–3 |
| `Hier-Fovea` + `B1_SC_proj_10k` (Bayes-Debiased) | Post-Audit Bayes Fix | 2,977.3 (+5.5) | **3,001.7 (+10.0)** | **50.7% / 50.7%** | 510.3 / **487.8 km** | 76 / 179 | 171–126–3 |
| **`Hier-Fovea` + `B2_DINO_proj_10k` (Orthogonal `DINOv2`)** | **Post-Audit Bayes Fix** | **2,990.5 (+18.7)** | **3,008.8 (+17.1)** | 47.7% / 47.3% | **501.6 / 485.7 km** | **78 / 183 (61.0%)** | **176–121–3 (+418.7)** |

> **Statistical & Methodological Transparency Note:** Against Pure 25k `StreetCLIP` (`2,907.5`), Bayes-debiased `Hier-Fovea + B2_DINO_proj_10k` (`2,990.5` 1-pass) is strongly significant (`+83.0` pts, 10k paired bootstrap **`p = 0.0016`**), and sits `+418.7` pts above the external `osv5m/baseline` reference (`2,590.1`, `176–121–3`; note pretraining & 147-country stratification differences — see [`README.md`](../../README.md#limitations--methodological-caveats)). Against Stage 16 `Hier-Fovea Ep1` (`2,971.8 / 2,991.7`), the Bayes-debiased improvement (`+18.7` 1-pass / `+17.1` 2-stage, `−28.8 km` median) is directionally consistent across all three 10k models (`3,000.3 – 3,008.8`) but **not statistically significant at `n = 300`** (`p = 0.245` 1-pass / `0.265` 2-stage), and Bayes bank-prior debiasing plus comparing `B1/B2/B3` occurred post-audit on `official_test_300`. We therefore report both the strictly pre-locked un-debiased result and the post-audit Bayes-debiased result side by side, and flag full-scene confirmation on a fresh blind test split as open future work.

![GeoCueNet v2 10k Scaling Law and official_test_300 Showdown](geocuenet_v2_test300_charts.png)

---

## 4. Visual Flip Gallery on `official_test_300` (Real Rescues & Honest Miss)

![GeoCueNet v2 official_test_300 Real Visual Flip Gallery](geocuenet_v2_test300_showcase.jpg)

- **Top-Left Rescue (`+3,704` pts):** Himalayan stony mountain track in Nepal (`NP`) — `Hier-Fovea` guessed Laos (`2,063 km`), `GeoCueNet v2` surface cue (`road_marking -> NP`) snapped it to **`12 km` pinpoint accuracy**.
- **Top-Middle Rescue (`+3,285` pts):** Andean highway in Colombia (`CO`) — `Hier-Fovea` guessed Guatemala (`2,047 km`), while `vegetation`, `curb_sidewalk`, and `road_marking` unanimously voted **`CO` (`140 km`)**.
- **Top-Right Rescue (`+1,508` pts):** Rural Balkan road in Romania (`RO`) — `Hier-Fovea` guessed France (`1,311 km`), while `building_roof -> RS`, `streetlight -> RO`, `fence_wall -> RO`, and `road_marking -> HR` pulled the prediction across Europe to the Balkans (`496 km`).
- **Bottom-Right Honest Miss (`−4,532` pts):** Tropical palm and sandy road in Tanzania (`TZ`, already `25 km` accurate under `Hier-Fovea`) visually resembled West African palm/dirt streets and was flipped to Nigeria (`NG`, `3,829 km`) — pointing directly to **entropy-gated fusion** (only invoking `GeoCueNet` when `Hier-Fovea` is genuinely uncertain) as a clean next step.

---

## 5. Artifacts & Reproducibility

- **Pruned Top-14 taxonomy:** [`scripts/geoguessr_cue_taxonomy_v2_14.json`](../../scripts/geoguessr_cue_taxonomy_v2_14.json)
- **Colab A100/L4 pipeline:** [`scripts/prepare_geocuenet_v2_bundle.py`](../../scripts/prepare_geocuenet_v2_bundle.py), [`scripts/run_geocuenet_v2.py`](../../scripts/run_geocuenet_v2.py)
- **Complete metrics & flip audit JSON:** [`v2_10k_local_analysis.json`](v2_10k_local_analysis.json)
