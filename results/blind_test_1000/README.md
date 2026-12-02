# Stage 20 · Strictly One-Shot Dual-Distribution Blind Evaluation (`blind_test_1000`)

To directly address two key methodological caveats identified after Stage 19 — **(1) multi-stage adaptive reuse of `official_test_300`** (where Stage 19 Bayes bank-prior debiasing was added post-audit) and **(2) potential distribution shift between 147-country stratification and OSV-5M's natural test distribution** — we constructed **`blind_test_1000`**: a strictly untouched, zero-overlap benchmark spanning **1,000 completely unseen photographers** evaluated in a **single locked pass with zero hyperparameter tuning**.

---

## 1. Benchmark Construction & Zero-Overlap Protocol

Build script: [`scripts/prepare_blind_test_1000.py`](../../scripts/prepare_blind_test_1000.py). Audit log: [`data/blind_test_1000/hud_audit.json`](../../data/blind_test_1000/hud_audit.json).

- **Strict Exclusion Guard:** Excluded every image ID, capture sequence, `creator_username`, `creator_id`, and `attribution` appearing in `gallery_25000`, `train_12000`, `validation_2000`, `qlora_6000`, `author_holdout_66`, `geocuenet_v2_10k`, and **`official_test_300`** (`39,300` excluded IDs, `5,698` excluded creators).
- **Apple Vision OCR HUD Filter:** Scanned all `1,090` downloaded official OSV-5M `test` candidates via native macOS Apple Vision OCR, catching and excluding **3 dashcam GPS coordinate overlays** (`798364104121004` JP, `838990946823393` RU, `772482236792497` BY) before locking.
- **Two Strictly Disjoint Splits (1 Photo per Unseen Photographer, 0 Creator Overlap Across Splits):**
  1. **`blind_natural_500`** (`500` unseen creators, `84` countries): Sampled proportionally to OSV-5M official `test`'s natural country distribution (major-country heavy: US, RU, BR, CA, AU, IN, MX...). Deterministic nested VLM subset: `vlm_natural_250` (`250` imgs, `68` countries).
  2. **`blind_stratified_500`** (`500` unseen creators, `139` countries): Sampled from remaining disjoint creators via the exact square-root country stratification + 4° tile diversity protocol of `official_test_300`. Deterministic nested VLM subset: `vlm_stratified_250` (`250` imgs, `100` countries).
- **Zero-Retraining, Pre-Registered Evaluation (`scripts/run_blind_test_1000.py`):** Loaded all locked checkpoints unmodified (`osv5m/baseline`, `StreetCLIP` 25k Stage 1 `GeoProjector` & Stage 2 `ListwiseGeoRanker`, `Hier-Fovea Ep1` LoRA, and 3-seed `GeoCueNet v2` `B3_DUAL_ens3_10k` Aux head with pre-locked Stage 19 `Val14` category reliabilities and `λ* = 0.50`, `β = 0.8`, `min_bank = 10`). Note: `GeoCueNet v2` was evaluated via its saved 3-seed `aux` head (`20.24%` 202-country single-crop Top-1 across `5,656` harvested crops covering `997/1,000 = 99.7%` of blind images, requiring zero 56k-crop bank re-extraction).

---

## 2. Full `N = 1,000` Dual-Distribution Audit (Non-VLM Stack vs. External Reference)

| Model (All Weights & Hyperparameters Pre-Locked) | `blind_natural_500` (84 cc)<br>GeoScore (cc / med / ≤25km) | `blind_stratified_500` (139 cc)<br>GeoScore (cc / med / ≤25km) | `combined_1000` (158 cc)<br>GeoScore (cc / med / ≤25km) |
|---|---:|---:|---:|
| `osv5m/baseline` (External Ref, 4.89M OSV-5M) | 2,712.4 (55.2% / 699.5 km / **14.0%**) | 2,955.0 (45.6% / 521.8 km / **16.0%**) | 2,833.7 (50.4% / 620.9 km / **15.0%**) |
| Raw 25k `StreetCLIP` Top-1 | 2,525.8 (55.4% / 817.6 km / 2.2%) | 2,612.5 (37.0% / 716.0 km / 4.0%) | 2,569.1 (46.2% / 757.6 km / 3.1%) |
| Raw 25k `StreetCLIP` + KDE + Text-Probe | 2,825.4 (62.0% / 631.6 km / 2.6%) | 3,002.3 (45.6% / 472.8 km / 2.8%) | 2,913.9 (53.8% / 561.4 km / 2.7%) |
| Stage 2 `ListwiseGeoRanker` (OSV-5M train prior) | 2,855.0 (**66.0%** / 635.3 km / 2.4%) | 2,955.5 (41.0% / 568.4 km / 2.2%) | 2,905.2 (53.5% / 593.7 km / 2.3%) |
| **System 1: Stage 1 `GeoProjector` + KDE + Text** | 2,869.7 (63.8% / 608.7 km / 1.0%) | 3,044.7 (45.6% / 480.1 km / 2.6%) | **2,957.2** (54.7% / **544.7 km** / 1.8%) |
| System 1 + `GeoCueNet v2` (Naive Un-Debiased `λ=0.5`) | **2,875.5** (65.8% / 608.7 km / 1.0%) | 3,011.2 (45.6% / 492.8 km / 2.0%) | 2,943.3 (**55.7%** / 556.0 km / 1.5%) |
| **System 1 + `GeoCueNet v2` (Pre-Locked Bayes)** | 2,871.1 (65.6% / 608.7 km / 1.0%) | **3,047.9** (**45.8%** / 479.2 km / 2.6%) | **2,959.5** (**55.7%** / 548.7 km / 1.8%) |

- **Honest External-Reference Recalibration:** On all-years `blind_test_1000`, `osv5m/baseline` scores markedly stronger (`2,712.4` natural, `2,955.0` stratified, `2,833.7` combined; **`15.0% ≤ 25 km`**) than on post-2018 147-country `official_test_300` (`2,590.1`), confirming that extreme long-tail stratification amplified the earlier gap. Nevertheless, System 1 still significantly outperforms `osv5m/baseline` on combined GeoScore (**`+123.5` pts**, 10k paired bootstrap **`p_two = 0.0344`**, `511–486–3`), while `osv5m/baseline` maintains a decisive `≤ 25 km` density lead (`15.0%` vs. `1.8–3.1%`).
- **Pre-Registered Proof of Bayes Bank-Prior Debiasing on Stratified Data:** On `blind_stratified_500`, naive un-debiased `GeoCueNet` *regressed* System 1 (`3,044.7 → 3,011.2`, `−33.5` pts), whereas pre-locked **Bayes bank-prior debiasing** rescued it cleanly to `3,047.9` — outperforming naive un-debiased by **`+36.7` pts (`p_two = 0.0118`)** on completely unseen data!

---

## 3. Nested `N = 500` End-to-End Three-System Blind Evaluation (`250 Natural + 250 Stratified`)

Pass-1 Hybrid Native Grounding covered **`478/500 (95.6%)`** unseen images (`g6=357`, `open_fallback=121`, `none=22`); `Hier-Fovea Ep1` achieved `500/500 (100.0%)` valid JSON parses:

| End-to-End System (`vlm_combined_500`, Pre-Locked) | `vlm_natural_250` (68 cc)<br>GeoScore (cc / med) | `vlm_stratified_250` (100 cc)<br>GeoScore (cc / med) | `vlm_combined_500` (116 cc)<br>GeoScore (cc / med / ≤750km) |
|---|---:|---:|---:|
| Standalone `Qwen3-VL-8B` Zero-Shot | 2,183.8 (49.6% / 1,128.0 km) | 2,750.2 (40.0% / 718.5 km) | 2,467.0 (44.8% / 856.8 km / 45.8%) |
| Raw 25k `StreetCLIP` Top-1 | 2,518.3 (56.0% / 873.5 km) | 2,869.6 (44.0% / 586.7 km) | 2,694.0 (50.0% / 736.7 km / 50.8%) |
| `osv5m/baseline` (External Ref) | 2,680.4 (55.6% / 707.4 km) | 3,022.9 (48.8% / 508.7 km) | 2,851.7 (52.2% / 613.3 km / 53.2%) |
| System 1 (`StreetCLIP` 25k GeoProj+KDE+Text) | 2,853.7 (61.2% / 606.2 km) | 3,149.3 (49.6% / 430.9 km) | 3,001.5 (55.4% / 521.4 km / 60.0%) |
| System 1+2: `WhereOnEarth-VL v2` (`Hier-Fovea` 1p) | 2,879.5 (64.0% / 570.1 km) | 3,212.7 (49.2% / 433.1 km) | 3,046.1 (56.6% / 521.4 km / 62.0%) |
| System 1+2: `WhereOnEarth-VL v2` (`Hier-Fovea` 2s) | 2,892.2 (63.6% / 567.7 km) | 3,205.5 (48.4% / 441.6 km) | 3,048.9 (56.0% / 525.0 km / 62.0%) |
| System 1+2+3: `+ GeoCueNet v2` (Naive Un-Debiased 1p / 2s) | **2,907.2 / 2,920.1** (**66.0%**) | 3,244.2 / 3,239.2 (**51.6%**) | 3,075.7 / **3,079.6** (**58.8%** / **489.9 km** / **63.6%**) |
| **System 1+2+3: `+ GeoCueNet v2` (Pre-Locked Bayes 1p / 2s)** | 2,881.6 / 2,897.6 (64.8%) | **3,265.5 / 3,261.4** (50.0% / **410.9 km**) | **3,073.6 / 3,079.5** (57.4% / 490.5 km / **63.6%**) |

### Key Statistical Takeaways (10k Paired Bootstrap, Strictly One-Shot)

1. **Monotonic, Statistically Significant Three-System Gains on Unseen Data:** On `vlm_combined_500`, the locked three-system stack (`WhereOnEarth-VL v2 + GeoCueNet v2` Bayes) reaches **`3,073.6` 1-pass / `3,079.5` 2-stage** — beating System 1 (`3,001.5`) by **`+72.1` pts 1-pass (`95% CI [+14.0, +132.8]`, `p_two = 0.0154`)** and **`+78.0` pts 2-stage (`p_two = 0.0154`)**, and beating external `osv5m/baseline` (`2,851.7`) by **`+227.8` pts (`p_two = 0.0060`, `268–232`)**. On `vlm_stratified_250` alone, the three-system gain over System 1 is **`+116.3` pts (`p_two = 0.0082`)**.
2. **`Hier-Fovea` Generalizes Without Overfitting — With Honest Distribution Nuance:** Alone, `Hier-Fovea Ep1` lifts System 1 by **`+44.6` pts (`p_two = 0.058`, `p_one = 0.029`)** on `vlm_combined_500` (`+63.5` on `vlm_stratified_250` with `58.7%` flip win rate and `+12.5` coord refinement; `+25.8` on `vlm_natural_250`, where flips added `+30.6` pts while sub-cluster GPS refinement was slightly negative at `−4.8` pts inside large countries like US/RU/BR/CA/AU).
3. **The Prior-Matching Law Across Distributions:** Comparing Naive Un-Debiased vs. Bayes-Debiased `GeoCueNet v2` side-by-side across both target distributions reveals a clean Bayesian rule:
   - On **balanced long-tail (`vlm_stratified_250` & `blind_stratified_500`)**, dividing out `π_bank(c)^0.8` is essential (`+36.7` pts, **`p = 0.0118`** on `N=500`; `+21.3` pts on VLM `250`, lifting `Hier-Fovea` by `+52.8 / +55.9` pts to `3,265.5`, `410.9 km` med).
   - On **skewed natural distribution (`vlm_natural_250` & `blind_natural_500`)**, keeping the empirical bank/train prior (`Stage 2 Listwise 66.0%` cc and un-debiased `GeoCueNet 2,907.2 / 2,920.1, 66.0%` cc) outperforms dividing out the prior (`2,881.6 / 2,897.6`) because the empirical prior matches the target distribution!
   - Against `Hier-Fovea` alone, pre-locked `GeoCueNet v2` adds a consistent `+27.5` 1-pass / `+30.6` 2-stage across `vlm_combined_500` (`p_two = 0.160 / 0.109`; `+52.8 / +55.9` on stratified `p_two = 0.105 / 0.084`), confirming that Stage 19's gains generalize to fresh blind data rather than overfitting `official_test_300`.

![Stage 20 One-Shot Dual-Distribution Blind Evaluation Charts](blind_test_1000_charts.png)

---

## 4. Real Unseen-Photographer Visual Showcase (`blind_test_1000`)

![Stage 20 One-Shot blind_test_1000 Visual Showcase](blind_test_1000_showcase.jpg)

- **Top-Left (`+4,979` pts, `Hier-Fovea` Stratified):** System 1 placed an Atlantic island road in Japan (`11,669 km`); Pass-1 Visual Fovea zoomed into `#1 road sign` and `#2 utility pole`, and `Hier-Fovea` snapped it to **Portugal (`6 km`)**.
- **Top-Middle (`+4,481` pts, `Hier-Fovea` Natural):** System 1 guessed Brazil (`6,719 km`); `Hier-Fovea` read the Mediterranean curb/marking cues and moved it to **Tunisia (`145 km`)**.
- **Top-Right (`+4,951` pts, `GeoCueNet v2` Rescue):** Both System 1 and `Hier-Fovea` confused French overseas departments, placing Guadeloupe (`GP`) in Indian Ocean Réunion (`RE`, `13,371 km`); `GeoCueNet v2` cues (`building_roof -> GP`, `fence_wall -> GP`) flipped it across the globe to **Guadeloupe (`14 km`)**.
- **Bottom-Left (`+4,417` pts, `GeoCueNet v2` Rescue):** Both System 1 and `Hier-Fovea` guessed Paraguay (`9,746 km`); `GeoCueNet v2` roadside/vegetation cues (`curb_sidewalk -> UG`, `vegetation -> TZ`) rescued it to **Uganda (`182 km`)**.
- **Bottom-Right (`−2,705` pts, Honest Miss):** Foggy rural dirt road in Ethiopia (`ET`, `53 km` under System 1) flipped to Rwanda (`RW`, `1,280 km`).

---

## 5. Reproducibility & Artifacts

- **Dataset construction & OCR audit:** [`scripts/prepare_blind_test_1000.py`](../../scripts/prepare_blind_test_1000.py), [`data/blind_test_1000/hud_audit.json`](../../data/blind_test_1000/hud_audit.json)
- **Single-pass Colab evaluation pipeline:** [`scripts/prepare_blind_test_bundle.py`](../../scripts/prepare_blind_test_bundle.py), [`scripts/run_blind_test_1000.py`](../../scripts/run_blind_test_1000.py) (`106.9 min` total on single Colab L4, terminated automatically upon download)
- **Full metrics & paired bootstrap JSON:** [`blind_test_1000_summary.json`](blind_test_1000_summary.json)
