# WhereOnEarth-VL

> **Mechanistic Diagnostics, Frozen-Vision Visual Fovea, and Orthogonal Local-Cue Retrieval for Single-Image Global Geolocalization**

**WhereOnEarth-VL** is an end-to-end research study and codebase on **single-image global street-view geolocalization** — predicting country and GPS coordinates from one raw RGB photograph (EXIF-oriented pixels only; zero metadata, sequence context, or external web lookup).

Rather than training a monolithic geolocalization model from scratch, we study a central systems and representation question: **how to effectively combine geographic metric retrieval (`geolocal/StreetCLIP`), Vision-Language Model reasoning (`Qwen/Qwen3-VL-8B-Instruct`), and self-supervised local-object encoders (`facebook/dinov2-base`) — and *why* standard VLM fine-tuning, visual merger tuning, and naive multimodal fusion fail.**

<p align="center">
  <img src="results/teaser_overview.png" alt="WhereOnEarth-VL Overview: Street View to StreetCLIP + VLM + DINO to Global Coordinates" width="84%">
</p>

---

## Key Research Findings at a Glance

1. **Data-Leakage Forensics & Creator-Disjoint Retrieval (System 1):** Auditing naive `dinov2-small` retrieval revealed that **`97.2%`** of unmasked `≤ 25 km` Top-1 hits exploited same-photographer shortcuts (windshield mounts, tint, dashcam watermarks). Enforcing strict creator-disjoint splits with distant same-creator hard negatives (`> 300 km`), coverage-first 25k sampling (`97.32%` vs. `73.97%` random 25 km coverage), and Spatial KDE + zero-shot Text-Probes lifted frozen `StreetCLIP` 25k from **`2,467.7 → 2,907.5`** GeoScore (`+439.8` pts) on 147-country `official_test_300`.
2. **7.9× Cross-Attention Collapse & Unfrozen Merger OCR Destruction (System 2 Diagnostics):** Probing eager LM cross-attention explained why standard CoT SFT (`2,931.1`) and Offline DPO plateaued: once the Top-8 KDE table enters context, total visual attention collapses **`7.9×`** (`6.87% → 0.87%`) with **`23.5%`** trapped on top-left sky register `[0,0]`. Unfreezing `160.5M` visual merger parameters (`visual.merger` + `deepstack_merger_list`) backfired — amplifying the `[0,0]` sink **`2.57×`** (`60.3%`) while collapsing native OCR accuracy (`64.7% → 29.4%`).
3. **Frozen-Vision Hybrid Visual Fovea + 4-Scale Hierarchical Geographic Loss (`WhereOnEarth-VL v2`):** Freezing Vision + Mergers (`0%` OCR forgetting on isolated cue MCQ), injecting up to 2 native self-zoom crops **before** the KDE table, and training a `43.65M` LM LoRA with differentiable Haversine multi-scale KL + Expected GeoScore Regret produced statistically significant apples-to-apples gains on identical fixed backbones: **`2,971.8` single-pass** (`+64.3` vs. pure 25k retrieval, **`p = 0.0058`**; `+86.2` vs. full-image Base 8B, **`p = 0.0166`**; `+79.2` vs. identical-crop Zero-Train Direct, **`p = 0.0256`**) and **`2,991.7` two-stage** (`514.5 km` median error, `60.0% ≤ 750 km`).
4. **Decoupled Local-Cue Learning (`GeoCueNet`) & The Orthogonality Principle (System 3):** Because VLM vision must stay frozen to protect OCR, we decoupled fine-grained physical cue perception (14 GeoGuessr categories: poles, guardrails, bollards, markings, soil, roofs, signs) into a same-category geo-contrastive module. A controlled **3×3 visual backbone ablation** proved that fixing HuggingFace `DINOv2`'s silent `256 → 224` center-crop adds **`+9.45%`** isolated MCQ accuracy for free, and frozen dual projection (`16 s` train time) outperforms end-to-end ViT fine-tuning (`45 min`, which *hurt* full-scene fusion). Scaled to 10k images (`56,582` crops), `GeoCueNet v2` (`10.5M` params, zero LLM) reaches **`59.06%`** solo accuracy on 127 isolated hard-neighbor cues (**`+10.24%`** over 8B `Qwen3-VL-8B`), and reveals an **Orthogonality Principle**: pure `DINOv2` exhibits `14.0%` lower error correlation with wrong whole-image `StreetCLIP` guesses than `StreetCLIP`-based cues (`24.5%` vs. `38.5%`).
5. **Strictly One-Shot Dual-Distribution Blind Verification & The Prior-Matching Law (`blind_test_1000`):** To directly audit adaptive test-set reuse and stratification shift, we constructed **`blind_test_1000`** (`1,000` completely unseen photographers across `500` natural OSV-5M + `500` stratified scenes, plus nested `500` full 8B VLM) and evaluated every locked checkpoint **once with zero tuning**. On `vlm_combined_500`, the three-system stack improved monotonically (`3,001.5 → 3,046.1 → 3,073.6 / 3,079.5`, **`+72.1 / +78.0`** over System 1, **`p = 0.0154`**; **`+116.3, p = 0.0082`** on stratified; **`+227.8, p = 0.0060`** vs. external `osv5m/baseline`). Comparing Naive vs. Bayes-Debiased fusion across both splits proved a clean **Prior-Matching Law**: Bayes debiasing significantly rescues balanced long-tail splits (**`+36.7, p = 0.0118`** on `blind_stratified_500`), whereas keeping empirical priors outperforms dividing them out on naturally skewed splits (`66.0%` country accuracy).

---

## Controlled Evaluation Results (`official_test_300`)

Evaluated on [`official_test_300`](results/official_test_showdown/README.md) — **300 images from 300 unseen photographers across 147 countries** (OSV-5M official `test`, ≥ 2018-01-01, square-root country-stratified with ≤ 10 images/country, Apple Vision OCR-audited to exclude GPS HUD overlays).

To separate apples-to-apples algorithmic gains from external model-scale/pretraining differences, results are grouped into three tiers:

### 1. Controlled Fixed-Backbone Progression (`StreetCLIP` 25k + `Qwen3-VL-8B`, Apples-to-Apples)

| Model (Identical Frozen `StreetCLIP` 25k Gallery + `Qwen3-VL-8B` Backbone) | Task Adaptation Scale | ≤ 25 km | ≤ 200 km | ≤ 750 km | Country Acc. | Median Error | GeoGuessr Score |
|---|---|---:|---:|---:|---:|---:|---:|
| `StreetCLIP` 25k Raw Top-1 | 0 (frozen gallery) | 2.3% (7) | 15.3% (46) | 44.3% (133) | 36.3% (109) | 963.0 km | 2,467.7 |
| `StreetCLIP` 25k Raw + Spatial KDE + Text-Probe | 0 (frozen gallery) | 3.7% (11) | 24.3% (73) | 54.0% (162) | 43.3% (130) | 650.8 km | 2,740.0 |
| `StreetCLIP` 25k `GeoProjector` + KDE + Text-Probe (System 1) | 10k diff-creator proj. | 2.7% (8) | 24.3% (73) | 58.0% (174) | 48.0% (144) | 570.3 km | 2,907.5 |
| Base `Qwen3-VL-8B` Full-Image Top-8 CoT (1-Pass / 2-Stage) | 0 (zero-train) | 3.3% / 3.7% | 23.3% / 24.0% | 55.3% / 56.3% | 48.3% / 48.0% | 609.3 / 570.6 km | 2,885.7 / 2,915.1 |
| QLoRA CoT SFT Full-Image Top-8 (1-Pass / 2-Stage) | LM LoRA SFT | 3.7% / 3.7% | 23.7% / 24.0% | 57.0% / 57.7% | 48.0% / 47.7% | 594.6 / 561.2 km | 2,912.0 / 2,931.1 |
| Zero-Train Hybrid Visual Fovea CoT (1-Pass / 2-Stage) | 0 (zero-train) | 3.0% / 3.3% | 24.0% / 25.0% | 57.0% / 58.0% | **49.7% (149)** | 572.0 / 560.5 km | 2,908.6 / 2,938.7 |
| `WhereOnEarth-VL v1` (Top-6 KDE → `Qwen3-VL-8B`, 2-Stage) | 0 (zero-train) | 3.3% (10) | 25.3% (76) | 58.0% (174) | 48.0% (144) | 556.7 km | 2,945.8 |
| **`WhereOnEarth-VL v2` (`Hier-Fovea` LoRA, Single-Pass, Locked)** | **820 Fovea LM LoRA** | 2.3% (7) | 25.0% (75) | 59.7% (179) | 48.7% (146) | 534.6 km | **2,971.8** |
| **`WhereOnEarth-VL v2` (`Hier-Fovea` LoRA, 2-Stage, Locked Primary)** | **820 Fovea LM LoRA** | 2.7% (8) | **25.7% (77)** | **60.0% (180)** | 48.7% (146) | **514.5 km** | **2,991.7** |

### 2. Exploratory Post-Audit Local-Cue Late Fusion (Stage 19 — `GeoCueNet v2` 10k Bank)

| System 2 + System 3 Fusion (`official_test_300`) | Evaluation Status | ≤ 200 km (2s) | ≤ 750 km (2s) | Country Acc. (1p/2s) | Median Error (1p/2s) | GeoScore (1p / 2s) |
|---|---|---:|---:|---:|---:|---:|
| `WhereOnEarth-VL v2` + `B3_DUAL_ens3_10k` (Un-Debiased) | Pre-locked (bank-prior bug) | 25.0% (75) | 58.7% (176) | 48.7% / 48.3% | 544.2 / 525.1 km | 2,951.9 / 2,970.2 |
| `WhereOnEarth-VL v2` + `B3_DUAL_ens3_10k` (Bayes-Debiased\*) | Post-audit diagnostic\* | 25.7% (77) | 60.3% (181) | 48.7% / 48.7% | 510.3 / 487.8 km | 2,974.0 / 3,000.3\* |
| `WhereOnEarth-VL v2` + `B1_SC_proj_10k` (Bayes-Debiased\*) | Post-audit diagnostic\* | 25.3% (76) | 59.7% (179) | **50.7% / 50.7%** | 510.3 / 487.8 km | 2,977.3 / 3,001.7\* |
| `WhereOnEarth-VL v2` + `B2_DINO_proj_10k` (Orthogonal `DINOv2`\*) | Post-audit diagnostic\* | **26.0% (78)** | **61.0% (183)** | 47.7% / 47.3% | **501.6 / 485.7 km** | **2,990.5 / 3,008.8\*** |

> \* **Statistical & Protocol Transparency:** Paired bootstrap (`10,000` resamples) confirms locked **`WhereOnEarth-VL v2` (`2,971.8` 1-pass)** significantly beats pure 25k retrieval (`+64.3`, **`p = 0.0058`**), Base 8B Full-Only (`+86.2`, **`p = 0.0166`**), and identical-crop Zero-Train Direct (`+79.2`, **`p = 0.0256`**). For Stage 19, Bayes bank-prior debiasing (`P_bank / π_bank^0.8`, abstaining `< 10` bank images) and comparing `B1/B2/B3` occurred **after** auditing rare-country misses on `official_test_300`; the `+17.1` lift over Stage 16 is directionally consistent across all three 10k models (`3,000.3–3,008.8`) but **not statistically significant at `n = 300`** (`p = 0.245` 1-pass / `0.265` 2-stage; see [Limitations](#limitations--methodological-caveats)).

### 3. External & Standalone Reference Baselines (Different Pretraining Data & Model Scales)

| Reference Model | Pretraining & Architecture Context | ≤ 25 km | ≤ 200 km | ≤ 750 km | Country Acc. | Median Error | GeoGuessr Score |
|---|---|---:|---:|---:|---:|---:|---:|
| `osv5m/baseline` (Official OSV-5M Reference) | OpenAI CLIP ViT-L/14 fine-tuned on 4.89M OSV-5M (no GSV/VLM; natural-skew prior) | **11.0% (33)** | **27.3% (82)** | 49.0% (147) | 41.3% (124) | 804.4 km | 2,590.1 |
| `Qwen3-VL-8B-Instruct` Zero-Shot (No Retrieval) | 8B multimodal VLM, no gallery | 2.0% (6) | 12.7% (38) | 41.3% (124) | 28.0% (84) | 1,088.4 km | 2,212.8 |
| `Qwen3-VL-2B` 6k QLoRA (Pure VLM) | 2B VLM + 6k OSV-5M coordinate SFT | 1.3% (4) | 8.7% (26) | 36.7% (110) | 29.0% (87) | 1,306.7 km | 2,127.4 |
| `Qwen3-VL-2B` Zero-Shot | 2B VLM, no gallery | 0.3% (1) | 6.7% (20) | 31.3% (94) | 23.0% (69) | 1,421.9 km | 1,984.9 |
| `dinov2-small` 25k Raw Top-1 | Self-supervised ViT-S/14, frozen 25k gallery | 0.3% (1) | 5.7% (17) | 17.3% (52) | 11.0% (33) | 4,603.5 km | 1,186.5 |

> **Important Framing Note:** Because our system adapts geo-/multimodal foundation models (`StreetCLIP` [1.1M Google Street View + 400M CLIP], `Qwen3-VL-8B`, `DINOv2` [142M]) and `official_test_300` is stratified across 147 countries (whereas `osv5m/baseline` was trained on the naturally US/EU-heavy OSV-5M distribution without a VLM), **`osv5m/baseline` is reported strictly as an external reference point — not an equal-pretraining comparison.** Notably, `osv5m/baseline` retains a large advantage in pinpoint `≤ 25 km` accuracy (`11.0%` vs. `2.7–4.3%`) thanks to its 200× higher OSV-5M training density.

---

## Strictly One-Shot Dual-Distribution Blind Verification (`blind_test_1000`)

*Full report & showcase: [`results/blind_test_1000/README.md`](results/blind_test_1000/README.md) · OCR HUD audit: [`data/blind_test_1000/hud_audit.json`](data/blind_test_1000/hud_audit.json)*

To seal two methodological caveats from Stages 11–19 — **(a) multi-stage adaptive reuse of `official_test_300`** and **(b) distribution shift between 147-country stratification and natural OSV-5M test traffic** — we built **`blind_test_1000`**: **1,000 completely untouched unseen photographers** (`0` image ID, sequence, or creator overlap with all training/validation/gallery splits, `geocuenet_v2_10k`, and `official_test_300`; Apple Vision OCR-audited to remove 3 dashcam GPS overlays), partitioned into two disjoint 500-creator splits:
- **`blind_natural_500`** (`500` unseen creators, `84` countries; nested `vlm_natural_250`, `68` countries): sampled proportionally to OSV-5M's natural country distribution.
- **`blind_stratified_500`** (`500` unseen creators, `139` countries; nested `vlm_stratified_250`, `100` countries): sampled via the exact square-root country stratification + 4° tile diversity protocol of `official_test_300`.

Every locked checkpoint and hyperparameter (`λ* = 0.50`, `β = 0.8`, `min_bank = 10`, Stage 19 `Val14` category reliabilities) was evaluated **exactly once with zero retraining or tuning**.

### 1. Nested `N = 500` End-to-End Three-System One-Shot Evaluation (`250 Natural + 250 Stratified`)

| End-to-End System (`vlm_combined_500`, Zero Tuning) | `vlm_natural_250` (68 cc)<br>GeoScore (cc / med) | `vlm_stratified_250` (100 cc)<br>GeoScore (cc / med) | `vlm_combined_500` (116 cc)<br>GeoScore (cc / med / ≤750km) |
|---|---:|---:|---:|
| Standalone `Qwen3-VL-8B` Zero-Shot | 2,183.8 (49.6% / 1,128.0 km) | 2,750.2 (40.0% / 718.5 km) | 2,467.0 (44.8% / 856.8 km / 45.8%) |
| Raw 25k `StreetCLIP` Top-1 | 2,518.3 (56.0% / 873.5 km) | 2,869.6 (44.0% / 586.7 km) | 2,694.0 (50.0% / 736.7 km / 50.8%) |
| `osv5m/baseline` (External Ref, 4.89M OSV-5M) | 2,680.4 (55.6% / 707.4 km) | 3,022.9 (48.8% / 508.7 km) | 2,851.7 (52.2% / 613.3 km / 53.2%) |
| System 1 (`StreetCLIP` 25k `GeoProj` + KDE + Text) | 2,853.7 (61.2% / 606.2 km) | 3,149.3 (49.6% / 430.9 km) | 3,001.5 (55.4% / 521.4 km / 60.0%) |
| System 1+2: `WhereOnEarth-VL v2` (`Hier-Fovea` 1p / 2s) | 2,879.5 / 2,892.2 (64.0% / 63.6%) | 3,212.7 / 3,205.5 (49.2% / 48.4%) | 3,046.1 / 3,048.9 (56.6% / 521.4 km / 62.0%) |
| System 1+2+3: `+ GeoCueNet v2` (Naive Prior, 1p / 2s) | **2,907.2 / 2,920.1** (**66.0%**) | 3,244.2 / 3,239.2 (**51.6%**) | 3,075.7 / **3,079.6** (**58.8%** / **489.9 km** / **63.6%**) |
| **System 1+2+3: `+ GeoCueNet v2` (Pre-Locked Bayes, 1p / 2s)** | 2,881.6 / 2,897.6 (64.8%) | **3,265.5 / 3,261.4** (50.0% / **410.9 km**) | **3,073.6 / 3,079.5** (57.4% / 490.5 km / **63.6%**) |

### 2. Full `N = 1,000` Dual-Distribution Non-VLM Audit (`500 Natural + 500 Stratified`)

| Model (`blind_test_1000`, Zero Tuning) | `blind_natural_500` (84 cc)<br>GeoScore (cc / med / ≤25km) | `blind_stratified_500` (139 cc)<br>GeoScore (cc / med / ≤25km) | `combined_1000` (158 cc)<br>GeoScore (cc / med / ≤25km) |
|---|---:|---:|---:|
| `osv5m/baseline` (External Ref, 4.89M OSV-5M) | 2,712.4 (55.2% / 699.5 km / **14.0%**) | 2,955.0 (45.6% / 521.8 km / **16.0%**) | 2,833.7 (50.4% / 620.9 km / **15.0%**) |
| Raw 25k `StreetCLIP` Top-1 | 2,525.8 (55.4% / 817.6 km / 2.2%) | 2,612.5 (37.0% / 716.0 km / 4.0%) | 2,569.1 (46.2% / 757.6 km / 3.1%) |
| Stage 2 `ListwiseGeoRanker` (OSV-5M train prior) | 2,855.0 (**66.0%** / 635.3 km / 2.4%) | 2,955.5 (41.0% / 568.4 km / 2.2%) | 2,905.2 (53.5% / 593.7 km / 2.3%) |
| **System 1: `GeoProjector` + KDE + Text-Probe** | 2,869.7 (63.8% / 608.7 km / 1.0%) | 3,044.7 (45.6% / 480.1 km / 2.6%) | **2,957.2** (54.7% / **544.7 km** / 1.8%) |
| System 1 + `GeoCueNet v2` (Naive Un-Debiased `λ=0.5`) | **2,875.5** (65.8% / 608.7 km / 1.0%) | 3,011.2 (45.6% / 492.8 km / 2.0%) | 2,943.3 (**55.7%** / 556.0 km / 1.5%) |
| **System 1 + `GeoCueNet v2` (Pre-Locked Bayes)** | 2,871.1 (65.6% / 608.7 km / 1.0%) | **3,047.9** (**45.8%** / 479.2 km / 2.6%) | **2,959.5** (**55.7%** / 548.7 km / 1.8%) |

> **Paired Bootstrap Summary (`10,000` resamples, Strictly One-Shot):**
> - **Full Three-System Stack vs. System 1 (`vlm_combined_500`):** **`+72.1` pts 1-pass** (`95% CI [+14.0, +132.8]`, **`p = 0.0154`**) / **`+78.0` pts 2-stage** (`p = 0.0154`); on `vlm_stratified_250` alone, **`+116.3` pts (`p = 0.0082`)**. Against external `osv5m/baseline`: **`+227.8` pts (`p = 0.0060`, `268–232`)** (`+123.5, p = 0.0344` for non-VLM System 1 across `N = 1,000`).
> - **The Prior-Matching Law:** On balanced `blind_stratified_500`, pre-locked **Bayes debiasing beat Naive by `+36.7` pts (`p = 0.0118`)**, cleanly replicating Stage 19 on unseen data (`+21.3` pts on `vlm_stratified_250`). Conversely, on naturally skewed splits, keeping empirical priors (`Listwise 66.0%` cc; Naive `GeoCueNet 2,920.1, 66.0%` cc) outperforms dividing them out — matching Bayesian theory.
> - **Honest Nuances:** `osv5m/baseline` performed noticeably stronger on all-years `blind_test_1000` (`2,833.7`, **`15.0% ≤ 25 km`**) than on post-2018 147-country `official_test_300` (`2,590.1`); standalone `+GeoCueNet` lift over `Hier-Fovea` (`+27.5 / +30.6`, `p = 0.160 / 0.109`) is directionally consistent across both splits; and on `vlm_natural_250`, `Hier-Fovea` flips gained `+30.6` pts while sub-cluster GPS refinement slightly regressed (`−4.8` pts) inside large countries (US/RU/BR/CA/AU).

![Stage 20 One-Shot Dual-Distribution Blind Evaluation Charts](results/blind_test_1000/blind_test_1000_charts.png)

---

## The Research Story in Three Acts

> For the complete 20-stage chronological ledger, all validation splits (`val_2000`, `qlora_eval_300`, `author_holdout_66`), and full script index, see **[EXPERIMENTS.md](EXPERIMENTS.md)**.

### Act I · Why Pure VLMs Plateau & Creator-Disjoint Geographic Retrieval (System 1)

*Detailed reports: [`roadmark_probe`](results/roadmark_probe/README.md) · [`text_attention`](results/text_attention/README.md) · [`clue_first_training`](results/clue_first_training/README.md) · [`retrieval_v2`](results/retrieval_v2/README.md) · [`official_test_showdown`](results/official_test_showdown/README.md) · [`vlm_kde_rerank`](results/vlm_kde_rerank/README.md)*

1. **Diagnosing the Pure-VLM Bottleneck:** Fine-tuning `Qwen3-VL-2B-Instruct` with QLoRA on 2k → 6k OSV-5M scenes improved unseen-creator median error (`945 → 589 km` on `author_holdout_66`), but hit sharp diminishing returns (`+2/300` countries from 2k → 6k). Three mechanistic probes explained why:
   - **Vision is not the bottleneck:** Blind-annotated road center-line probes showed frozen features + QA jumped from `54.5% → 81.8%` (linear probe) and `72.7% → 86.4%` (LoRA QA) simply by zooming into the road center line with all weights frozen.
   - **Toponym & coordinate-sign bottleneck:** Even when the 2B model accurately transcribed signage (`W111.421436 N50.36211`, `POINTE DES CHATEAUX`) or received verified human transcripts, it still output wrong hemisphere signs (`+111.421`, 8,102 km error) or guessed metropolitan Europe for Guadeloupe (6,909 km error).
   - **Multi-task interference:** Continuing a single 2B LoRA on mixed OCR + road-clue extraction + localization drove roadside exact match from `7/29 → 27/29` (`F1 = 0.938`), yet *degraded* localization (`33 → 30/66`).
2. **Offloading Global Memory to Creator-Disjoint `StreetCLIP` + Spatial KDE:**
   - Auditing all 4.89M OSV-5M train images revealed heavy regional skew (24.9% US); greedy coverage-first sampling built a 25,000-image gallery achieving **`97.32%`** 25 km coverage (vs. `73.97%` random).
   - Auditing our initial retrieval split caught severe **photographer leakage** (`97.2%` of unmasked `≤ 25 km` Top-1 hits matched the same creator). Enforcing strict creator-disjoint evaluation and training **`GeoProjector`** with **distant same-creator hard negatives (`> 300 km`)** plus multi-scale Spatial KDE and zero-shot country Text-Probes lifted frozen `StreetCLIP` 25k from **`2,467.7 → 2,907.5`** on `official_test_300` (`71.9%` country accuracy on `val_2000`; `74.3%` on `qlora_eval_300` with VLM priors).
3. **Closing the Loop (`WhereOnEarth-VL v1`):** Passing the condensed Top-6 Spatial KDE distribution to `Qwen3-VL-8B-Instruct` with calibrated two-stage confidence gating rescued sign-rich scenes (`"Pizza maru"` → South Korea `10.0 km`; `"Oeuvres Universitaires de Dakar"` → Senegal `174.8 km`; `"Algeciras A-7"` → Spain `43.0 km`) and lifted `official_test_300` from **`2,907.5 → 2,945.8`**.

---

### Act II · Mechanistic Attention Collapse, Merger Forensics & `Hier-Fovea` LoRA (System 2)

*Detailed report: [`results/vlm_test300_fovea_showdown/README.md`](results/vlm_test300_fovea_showdown/README.md)*

Holding the **25k `StreetCLIP` + `Qwen3-VL-8B-Instruct`** backbone fixed, standard CoT SFT (`2,931.1`) and Offline DPO (`3,456.7` on holdout) failed to beat zero-training `v1` (`2,945.8`). Faithfulness auditing showed `+6,078` sign-flip gains were wiped out by `-5,931` lost on 54 flips where the model wrote `"no visible signs"`. Three mechanistic experiments pinpointed the root causes and solved them:

1. **7.9× Cross-Attention Collapse & Top-Left Sky Sink:** Under a blind prompt, layer-averaged visual cross-attention is `6.87%`. Once the Top-8 KDE table enters context, visual attention collapses **`7.9×` to `0.87%`**, with **`23.5%`** trapped on single top-left sky corner pixel `[0,0]` and `< 0.6×` concentration inside detected poles, bollards, and signs. Both `Image-Last` reordering (`-19.6` pts) and frozen ViT Patch-MIL cropping (hijacked by sky register tokens) failed.
2. **Why Unfreezing Visual Mergers Destroys OCR:** Unfreezing `160.5M` `visual.merger` + `deepstack_merger_list` parameters (`lr=6e-5`) on 2,043 zero-sky local cues raised raw visual attention (`0.87% → 2.94%`), but **amplified `[0,0]` single-pixel sink share `2.57×` (`23.5% → 60.3%`)**, exposed a distractor-prior shortcut (`US = 0%`, `IN = 3.9%` positive rate under `len(distractors)==4`), and **collapsed isolated OCR accuracy from `64.7% → 29.4%`** (overall MCQ `48.82% → 29.92%`, CoT `-180.1` pts).

![Before vs. After Unfrozen-Merger KDE Cross-Attention Shift](results/vlm_test300_fovea_showdown/dir2_before_after_attention_gallery.jpg)

3. **Frozen-Vision Hybrid Visual Fovea + 4-Scale Hierarchical Geographic Loss (`WhereOnEarth-VL v2`):**
   - **Freeze Vision & Mergers (`0` visual trainable params):** Completely preserves native OCR (`48.82%` isolated MCQ, `0.0%` forgetting; non-text `+2.15%`).
   - **Pass-1 Hybrid Self-Zoom Fovea (`Image-First`):** `Qwen3-VL-8B` natively detects 6 high-precision infrastructure classes (`text sign`, `road sign`, `license plate`, `utility pole`, `bollard`, `road marking`) with a zero-sky open fallback (`95.0%` coverage on `official_test_300`), placing `≤ 2` high-res crops **before** the KDE table. On `author_holdout_66`, zero-training Hybrid Fovea alone hit **`3,612.3 / 3,627.5`** (`69.7%` country accuracy).
   - **4-Scale Differentiable Hierarchical Geographic Loss (`Hier-Fovea` LM LoRA, `43.65M` params, 820 scenes):** Masks hard one-hot CE on the `selected_cluster` token and optimizes multi-scale spherical Haversine KL (`2500 km` macro + `750 km` country + `200 km` fine) plus direct **Expected GeoScore Regret** and true-GPS refinement.
   - **Statistically Significant Gain & Exact Decomposition on `official_test_300`:** Reached **`2,971.8` single-pass** (`+64.3` vs. pure retrieval, **`p = 0.0058`**; `+86.2` vs. Base Full-Only, **`p = 0.0166`**; `+79.2` vs. Zero-Train Direct, **`p = 0.0256`**) and **`2,991.7` two-stage** (`514.5 km` median). The `+64.3` gain decomposes cleanly into **`+34.2` pts** from ultra-disciplined cluster flipping (`31/300` flips at `58.1%` win rate vs. zero-train's `61–73` flips at `42.5%`) + **`+30.2` pts** from sub-cluster coordinate refinement (e.g., mainland Spain → Canary Islands `+3,117`; Batam → Jakarta `+2,127` on an upside-down photo).

![Locked official_test_300 Final Showdown Charts](results/vlm_test300_fovea_showdown/test300_final_showdown_charts.png)

---

### Act III · Decoupled Local-Cue Learning (`GeoCueNet`), 3×3 Ablation & Orthogonality (System 3)

*Detailed reports: [`results/geocuenet_pilot/README.md`](results/geocuenet_pilot/README.md) · [`results/geocuenet_v2_10k/README.md`](results/geocuenet_v2_10k/README.md)*

Act II proved that VLM vision encoders must stay frozen to preserve OCR — yet frozen `Qwen3-VL-8B` achieves only **`43.01%`** on non-text physical cues (poles, guardrails, bollards, road markings, soil). To bridge this gap without touching VLM weights, we built **`GeoCueNet`** — a dedicated object-level geographic retrieval branch trained strictly within identical physical cue categories (category-conditioned residual + FiLM **`GeoCueProjector`** with creator-masked Same-Category Multi-Scale Geo-Weighted SupCon):

1. **Controlled 3×3 Visual Backbone Ablation (`13,984` Identical Pilot Crops, `184` Countries):** Comparing `{StreetCLIP-Only, DINOv2-Only, Dual}` × `{Frozen kNN, GeoCueProjector, Top-Blocks ViT Fine-Tune}` yielded four decisive findings:
   - **Frozen Uncropped Dual (`B3_DUAL_proj`, `3.5M` params, `16 s` train) wins #1 overall:** `Val20` Top-1 **`12.12%`**, 127-crop Solo MCQ **`56.69%`** (Non-Text **`60.22%`**, `+17.21%` over 8B VLM), +Base 8B Ensemble **`58.27%`**.
   - **Geometric Complementarity:** `DINOv2` specifically boosts thin roadside infrastructure (`utility_pole +5.8% T1`, `guardrail +5.5% T1`, `streetlight +4.9% T1`, `bollard +12.7% T5`, `road_sign +17.4% T5`, `license_plate +6.1% T5`).
   - **Unfreezing `StreetCLIP` (`C1_SC_vit`, `45 min`, `27.5M`) hurts full-scene fusion (`3,510.7`, worst of all 9 cells)** by amplifying errors correlated with whole-image `StreetCLIP`, whereas every `DINOv2`-equipped arm lifts `Hier-Fovea` by `+45 to +65` pts on `author_holdout_66`.
   - **High-Leverage Bug Catch (`+9.45%` Free MCQ Gain):** Eliminating HuggingFace `DINOv2`'s default `256 → 224` center-crop (which silently truncated `23%` of tight crop borders) lifted `B3_DUAL_proj` MCQ from `47.24% → 56.69%` with zero leakage, making frozen projection strictly beat ViT fine-tuning at `180×` lower training cost.

![GeoCueNet Controlled 3x3 Visual Backbone Ablation Diagnostics](results/geocuenet_ablation/geocuenet_ablation_charts.png)

2. **10k Scaling Law (`56,582` Pruned Top-14 Crops, `202` Countries, `31.3 min` on A100-40GB):**
   - Pruning 6 noisy pilot classes and scaling to 10,000 creator-disjoint images lifted 202-country `Val14` retrieval to **`17.92%` Top-1 / `39.09%` Top-5** (`road_marking 55.8%`, `fence_wall 49.7%`, `soil_surface 47.3%`; Dual beats `StreetCLIP`-Only on `12/14` categories).
   - On 127 isolated hard-neighbor MCQ crops, **`B3_DUAL_ens3_10k` (`10.5M` params, zero LLM/OCR) hit `59.06%` solo** — outperforming 8B `Qwen3-VL-8B` (`48.82%`) by **`+10.24%`** (`59.84%` ensembled with Base 8B).
3. **Full-Scene Fusion Diagnostics — Bayes Bank-Prior Debiasing & The Orthogonality Principle:**
   - **Bank-Prior Pitfall:** Pre-locked un-debiased `B3_DUAL_ens3_10k` *regressed* `official_test_300` (`2,951.9 / 2,970.2`) because raw bank posteriors `P_bank(c|x) ∝ P(x|c) · π_bank(c)` heavily penalized long-tail countries with sparse bank counts (`BQ: 0`, `GW: 7`).
   - **Post-Audit Bayes Likelihood Ratio Fix (`P_bank(c|x) / π_bank(c)^0.8`, abstaining `< 10` bank images):** Keeping the exact locked `(α*=0.25, λ*=0.50)` lifted all three 10k models past 3,000 two-stage GeoScore and `< 500 km` median (`B3 Dual: 3,000.3`, `B1 SC: 3,001.7`, **`B2 DINO: 2,990.5` 1-pass / `3,008.8` 2-stage, `485.7 km` median**; directional `p = 0.265` vs. Stage 16). This debiasing effect was subsequently replicated one-shot on `blind_stratified_500` (**`+36.7` pts, `p = 0.0118`** vs. un-debiased).
   - **The Orthogonality Principle ("Best Standalone ≠ Best Ensemble Partner"):** Measuring error correlation on the `143` `official_test_300` scenes where whole-image 25k `StreetCLIP` Rank-1 was wrong revealed `B1_SC` agreed with the wrong guess **`38.5%`** of the time vs. `B3_DUAL` **`29.4%`** vs. pure self-supervised **`B2_DINO` `24.5%`** — explaining why pure `DINOv2` is the strongest ensemble partner for a `StreetCLIP`-backed VLM.

![GeoCueNet v2 10k Scaling Law and official_test_300 Showdown](results/geocuenet_v2_10k/geocuenet_v2_test300_charts.png)

---

## Compute, VRAM & Inference Latency Breakdown

All training and evaluation runs were executed on single consumer/cloud GPUs (Google Colab NVIDIA L4 22 GB, plus one 31-minute A100-40GB run for the 10k `GeoCueNet v2` harvest; the entire 1,000-image `blind_test_1000` four-stage evaluation completed in `106.9 min` on a single Colab L4). Every figure below is directly measured from execution logs:

| Module | Precision / Hardware | Trainable Params | Peak VRAM | Training / Indexing Cost | Measured Inference Latency |
|---|---|---:|---:|---|---|
| **System 1:** `StreetCLIP` 25k + `GeoProjector` + KDE | FP16 · Colab L4 | ~1.2M (`GeoProjector`) | ~1.7 GB | 18.4 min streaming 32.6k imgs + ~2 min proj. train | **~34 ms/img** encode + < 5 ms KDE |
| **System 2 (Pass 1):** `Qwen3-VL-8B` Hybrid Grounding | 4-bit NF4 · Colab L4 | 0 (frozen) | 6.38 GB | Zero training | **5.8 s/img** (`bs=8`, 29.0 min / 300 imgs) |
| **System 2 (Pass 2):** `Hier-Fovea` LM LoRA Direct | 4-bit NF4 · Colab L4 | 43.65M (`r=16`, 0 vis.) | 11.54 GB (train) / 6.38 GB (eval) | **35.0 min** (820 scenes, 1 ep, L4) | **3.3 s/img** (`bs=4`, 16.7 min / 300 imgs; vs. 5.7 s CoT) |
| **System 3:** `GeoCueNet v2` (`GroundingDINO` + `DINOv2`/Dual + Proj) | FP16 · Colab A100 / L4 | 2.6M (`B2`) / 10.5M (`B3` 3-seed) | ~2.8 GB (`2.06 GB` SC+DINO) | **31.3 min** total on A100 (25.9 min 10k harvest + 42 s/seed) | **~160 ms/img** (A100) / **~350 ms/img** (L4) |
| **Full `WhereOnEarth-VL v2` (System 1 + 2)** | Single Colab L4 | 44.9M total | ~8.1 GB sequential | < 1 GPU-hour total | **~9.1 s/img** batched on single L4 |

---

## Limitations & Methodological Caveats

To maintain strict scientific clarity, four methodological caveats and remaining limitations should be considered alongside these results:

1. **Pretraining & Model-Scale Asymmetry vs. `osv5m/baseline`:** Our pipeline orchestrates foundation models with substantial external pretraining — `StreetCLIP` (OpenAI CLIP 400M + 1.1M Google Street View), `Qwen3-VL-8B-Instruct` (trillions of multimodal/OCR tokens), `DINOv2-base` (142M images), and `GroundingDINO-Tiny` — whereas `osv5m/baseline` fine-tunes a single CLIP ViT-L/14 on 4.89M OSV-5M images without GSV pretraining or a VLM. Indeed, `blind_test_1000` recalibrated `osv5m/baseline` notably upward (`2,833.7`, `15.0% ≤ 25 km` across `N = 1,000`) compared to post-2018 147-country `official_test_300` (`2,590.1`), confirming that extreme long-tail stratification amplified the earlier gap — though our 3-system stack still leads significantly on global GeoScore (`+227.8`, `p = 0.0060`). Comparisons to `osv5m/baseline` should always be read as **foundation-model adaptation** vs. **task-specific supervised scaling**, not equal-data scaling.
2. **Distribution-Dependent Prior Matching & Large-Country Coordinate Refinement (Audited in Stage 20):** Earlier caveats around natural-distribution shift and `official_test_300` adaptive reuse have now been directly audited via one-shot `blind_test_1000`. That audit uncovered two genuine operational trade-offs: (a) **Prior-Matching Law** — Bayes bank-prior debiasing (`β = 0.8`) significantly helps balanced long-tail splits (`+36.7, p = 0.0118`), whereas retaining empirical priors (`Listwise 66.0%` cc, Naive `GeoCueNet 2,920.1`) performs better on skewed natural splits, meaning optimal debiasing depends on the target deployment distribution; and (b) on `vlm_natural_250`, `Hier-Fovea` cluster flips added `+30.6` pts while sub-cluster GPS refinement slightly regressed (`−4.8` pts) inside sprawling countries (US/RU/BR/CA/AU).
3. **Incremental Variance & Stage 20 `GeoCueNet` Aux-Head Scope:** While `blind_test_1000` proved statistically significant end-to-end 3-system gains over System 1 (`+72.1 / +78.0, p = 0.0154`) and replicated Bayes debiasing (`+36.7, p = 0.0118`), the standalone incremental lift of `+GeoCueNet v2` atop `Hier-Fovea` (`+27.5 / +30.6` across `N = 500`, `p = 0.160 / 0.109`) remains moderate in effect size. In addition, Stage 20 evaluated `B3_DUAL_ens3_10k` via its saved 202-country `aux` head (`20.24%` single-crop Top-1) without re-extracting the 56k-crop `B2_DINO` kNN bank; evaluating pure orthogonal `B2_DINO` kNN at scale remains a clean future check.
4. **Pinpoint (`≤ 25 km`) Density Ceiling & Late-Fusion Scope:** `osv5m/baseline` still substantially leads at `≤ 25 km` (`11.0%` on `official_test_300`, `15.0%` on `blind_test_1000` vs. `1.8–4.3%` for our 25k discrete gallery with wide-kernel KDE `σ = 500 km`). Scaling the gallery (25k → 100k+) with coarse-to-fine KDE and upgrading `GeoCueNet v2` from unconditional late logit fusion to **entropy-gated** or **structured-prompt** VLM integration are the clearest next levers.

---

## Data Splits & Leakage Prevention

All models receive identical EXIF-oriented RGB pixels; GPS coordinates, country codes, and EXIF metadata are withheld until scoring. Retrieval always masks query-photographer matches (`attribution`), and creator/ID/sequence disjointness is verified programmatically across every split:

| Split | Size | Source | Disjointness Guarantee | Role |
|---|---:|---|---|---|
| `since_2018` ranker splits | 25k gallery / 12k train / 2k val / 6k cov | OSV-5M official `train` (≥ 2018) | Disjoint image IDs & sequences; creator-disjoint masking enforced | System 1 retrieval & `GeoProjector` training |
| `qlora_since_2018` | 2k & 6k train / 300 eval | Subsets of `since_2018` train & val | Disjoint IDs, sequences, SHA-256 | Act I 2B QLoRA & 5-fold OOF fusion tuning |
| `author_holdout_66` | 66 scenes (66 creators, 60 countries) + 127 isolated crops | `since_2018` val (visually audited) | Zero `creator_id` overlap with all training splits | Unseen-photographer dev, MCQ & anti-forgetting suite |
| `geocuenet_v2` 10k bank | 10,000 imgs (2,969 creators, 203 countries) → 56,582 crops | OSV-5M official `train` shards `00..74` | Creator-disjoint `8,997` train / `1,003` `Val14`; zero overlap with holdout/test | System 3 Top-14 object-level geo-contrastive bank |
| `official_test_300` | 300 (300 unseen creators, 147 countries) | OSV-5M official `test` (≥ 2018, OCR-audited) | Zero ID, sequence, or photographer overlap with all train/val/gallery & `osv5m/baseline` train | Controlled fixed-backbone ablation showdown (Stages 11–19) |
| **`blind_test_1000`** | **1,000 (1,000 unseen creators: 500 natural [84 cc] + 500 stratified [139 cc]; nested 500 VLM)** | **OSV-5M official `test` (OCR-audited, 3 HUDs removed)** | **Zero ID, sequence, or photographer overlap with all prior splits including `official_test_300`** | **Strictly one-shot dual-distribution blind verification (Stage 20, zero tuning)** |

---

## Repository Structure & Modular Script Map

> **Large artifacts excluded via [`.gitignore`](.gitignore):** Raw street-view images, OSV-5M CSVs, Colab bundles, `.npz` embeddings, and LoRA/projector weights remain stored locally; every split and table is deterministically reproducible from pinned OSV-5M and Hugging Face revisions.

```text
WhereOnEarth-VL/
├── README.md                            # Research overview, 3-Act narrative, blind audit & caveats (this file)
├── EXPERIMENTS.md                       # Full 20-stage chronological ledger & metric index
├── requirements-colab.txt               # Pinned Colab GPU environment
├── notebooks/                           # Interactive Colab notebooks (00_colab_gpu .. 06_sft_colab)
├── scripts/                             # Modular training, diagnostic & evaluation pipelines
├── results/
│   ├── teaser_overview.png              # Project visual overview teaser
│   ├── distribution_audit/              # OSV-5M 4.89M global distribution audit
│   ├── roadmark_probe/ & roadmark_crop_probe/ & text_attention/ & clue_first_training/
│   ├── retrieval_v2/ & official_test_showdown/ & vlm_kde_rerank/
│   ├── vlm_test300_fovea_showdown/      # Act II: Attention collapse, merger forensics & Hier-Fovea
│   ├── geocuenet_pilot/ & geocuenet_ablation/ & geocuenet_v2_10k/  # Act III: GeoCueNet & 3x3 ablation
│   └── blind_test_1000/                 # Stage 20: Strictly one-shot dual-distribution blind evaluation
├── data/                                # Small audit records & blind annotations (media ignored)
├── webapp/                              # Offline Leaflet map comparator (webapp/README.md)
└── annotation_tool/                     # Local blind road center-line annotator (annotation_tool/README.md)
```

- **System 1 (Global Coverage-First Retrieval & Spatial KDE):** `scripts/audit_distribution.py`, `scripts/select_ranker_data.py`, `scripts/eval_spatial_kde.py`, `scripts/train_geo_ranker.py`, `scripts/prepare_official_test.py`, `scripts/encode_and_train_streetclip_25k.py`, `scripts/evaluate_official_test_showdown.py`, `scripts/kde_vlm_utils.py`, `scripts/run_qwen8b_kde_rerank.py`
- **System 2 (Mechanistic Diagnostics, Visual Fovea & `Hier-Fovea` LoRA):** `scripts/multiscale_vlm_utils.py`, `scripts/run_step0_grounding_attention.py`, `scripts/run_step1_mil_and_sink.py`, `scripts/run_dir2_harvest_crops.py`, `scripts/train_dir2_unfrozen_merger.py`, `scripts/prepare_hier_fovea_bundle.py`, `scripts/train_hier_fovea_lora.py`, `scripts/run_locked_test300_fovea_showdown.py`
- **System 3 (`GeoCueNet` Object-Level Geo-Contrastive Learning & 3×3 Ablation):** `scripts/geoguessr_cue_taxonomy.json`, `scripts/geoguessr_cue_taxonomy_v2_14.json`, `scripts/run_geocuenet_pilot.py`, `scripts/run_geocuenet_ablation.py`, `scripts/prepare_geocuenet_v2_bundle.py`, `scripts/run_geocuenet_v2.py`
- **One-Shot Dual-Distribution Blind Verification (Stage 20):** `scripts/prepare_blind_test_1000.py`, `scripts/prepare_blind_test_bundle.py`, `scripts/run_blind_test_1000.py`
- **Act I Pure-VLM & Mechanistic Probes:** `scripts/sft_colab.py`, `scripts/prepare_author_holdout.py`, `scripts/extract_roadmark_features.py`, `scripts/probe_text_attention.py`, `scripts/train_clue_first.py`
- **Local Interactive Tools:** Offline Leaflet prediction comparator ([`webapp/README.md`](webapp/README.md)) and keyboard-driven blind road-marking annotator ([`annotation_tool/README.md`](annotation_tool/README.md)).

---

## References

- **OSV-5M:** Astruc et al., *OpenStreetView-5M: The Many Roads to Global Visual Geolocation* (CVPR 2024) · [arXiv:2404.18873](https://arxiv.org/abs/2404.18873) · [Pinned HF Snapshot](https://huggingface.co/datasets/osv5m/osv5m/tree/cff33609b56b54d8743b7ee7a416eb8433e9a681)
- **StreetCLIP:** Haas et al., *Learning Generalized Zero-Shot Learners for Open-Domain Image Geolocalization* (2023) · [`geolocal/StreetCLIP`](https://huggingface.co/geolocal/StreetCLIP)
- **Qwen3-VL:** [`Qwen/Qwen3-VL-8B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) & [`Qwen/Qwen3-VL-2B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
- **DINOv2:** Oquab et al., *DINOv2: Learning Robust Visual Features without Supervision* (TMLR 2024) · [`facebook/dinov2-base`](https://huggingface.co/facebook/dinov2-base)
- **GroundingDINO:** Liu et al., *Grounding DINO: Marrying DINO with Grounded Pre-Training for Open-Set Object Detection* (ECCV 2024) · [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny)
- **Panoramax & GeoGuessr Taxonomy:** [Panoramax STAC API](https://docs.panoramax.fr/backend/api/api/) · [Plonk It GeoGuessr Guide](https://www.plonkit.net/beginners-guide)
