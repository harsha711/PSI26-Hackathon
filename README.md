# Team 4: synthetic images that teach Cellpose to see plant cells

**PSI Hackathon 2026, Advanced Track (NC State).** We turn 3D plant-tissue meshes into labelled synthetic PolyT/DAPI
microscopy images, use them to train Cellpose, and measure whether that helps on **real** images.

**Live demo:** https://productive-animation-breach-lib.trycloudflare.com/

> **NC State only.** This repository builds on unpublished organizer data. Do not share it outside NC State or use it
> beyond this event. No real-image pictures are stored on this branch; charts are number-only.

## The result in one line

**On 4 unseen callus samples, scored once with a model picked before we looked, our final model (Wallflower) reaches
AP@0.5 0.470 vs 0.173 for stock Cellpose: 2.7×.** We predicted 0.46–0.48 beforehand.

![TEST, scored once](figures/story_5_test.png)

## The story in six numbers

| # | number | why it matters | details |
|---|---|---|---|
| 1 | **stock = 0.150** (VAL) | PolyT shows cytoplasm, not walls, and cell sizes span ~100×, so no single zoom works. Our metric is also strict. | [RESULTS §0–1](RESULTS.md#0-how-we-score-and-why-our-numbers-look-low) |
| 2 | **real labels only = 0.402** | A few real labels set a high bar. Mixing synthetic into real never beat it. | [§2](RESULTS.md#2-a-few-real-labels-set-a-high-bar-040) |
| 3 | **300 of 2,361 renders kept** | We calibrated the generator to real image statistics. Stock Cellpose then finds our renders as hard as real images (0.12–0.19 vs 0.16). | [§3](RESULTS.md#3-how-we-calibrated-the-generator-and-how-we-know-it-worked) |
| 4 | **+0.030 at 3 % labels, 4 of 4** | Synthetic-first pretraining pays when labels are scarce. With all labels the gain shrinks to ~0 on TEST. | [§4–5](RESULTS.md#5-where-synthetic-data-pays-when-labels-are-scarce) |
| 5 | **0.470 vs 0.173 on TEST** | One shot, all 9 frozen models reported, pick and prediction written down first. | [§6](RESULTS.md#6-the-final-test-scored-once-picked-before-we-looked) |
| 6 | **77 % vs 23 % of tissue found; 61 % vs 21 % of RNA in the right cell** | What a biologist gets: giant cells (6 % of cells, 56 % of area) found 87 % of the time. | [§7](RESULTS.md#7-what-a-biologist-actually-gets) |

## How we score

**Baseline:** stock Cellpose-SAM (`cpsam_v2`) with no fine-tuning, PolyT only, image downscaled 3×, Cellpose defaults
(cell-probability threshold 0, flow threshold 0.4, diameter estimated). It is the frozen `stock` card in
[`evaluation/job9.py`](evaluation/job9.py). Every model is scored by the same code,
[`evaluation/psi/evaluate.py`](evaluation/psi/evaluate.py).

**Matching:** each expert cell pairs with at most one predicted cell. A pair counts at threshold τ when
IoU = |predicted ∩ expert| / |predicted ∪ expert| ≥ τ. We report τ = 0.50 and the stricter τ = 0.75, which also needs a
tight outline.

| quantity | formula | in words |
|---|---|---|
| TP | pairs matched at IoU ≥ τ | cells drawn right |
| FN | expert cells left unmatched | cells missed |
| FP, **strict** (every number below) | every unmatched predicted cell | extra cells, wherever they are drawn |
| FP, lenient (early runs only) | unmatched predictions with ≥ 50 % of their pixels on expert cells | extras off the annotated tissue are ignored |
| **AP@τ** | **TP / (TP + FP + FN)** | the headline metric, at τ = 0.50 and 0.75 |
| precision | TP / (TP + FP) | drawn cells that are real |
| recall | TP / (TP + FN) | real cells found |
| F1@τ | 2·TP / (2·TP + FP + FN) = **2·AP / (1 + AP)** | balance of precision and recall |
| recall S / M / L | recall within expert-cell area bins < 5,000 / 5,000–100,000 / > 100,000 px² | cells found, by size |

- Whole 12,000 × 12,000 samples at full resolution (predictions upsampled, nearest). Objects under 300 px are dropped.
  TP, FP and FN are pooled over every cell of every sample in the split, not averaged over tiles.
- AP is stricter than F1, because both FP and FN sit in its denominator: AP 0.470 = F1 0.64. The same predictions score
  0.73 on the easiest tiles. Full explanation: [RESULTS §0](RESULTS.md#0-how-we-score-and-why-our-numbers-look-low).

Worked example, VAL callus 1 + 2 (2,321 expert cells; Adit's scorer, [`pipeline/RESULTS.md`](pipeline/RESULTS.md)):

| VAL | TP | FP | FN | AP@0.50 | F1@0.50 | precision | recall | AP@0.75 |
|---|---|---|---|---|---|---|---|---|
| stock Cellpose-SAM | 426 | 524 | 1,895 | 0.150 | 0.26 | 0.45 | 0.18 | 0.08 |
| **Wallflower (adit_v3)** | 1,319 | 387 | 1,002 | **0.487** | 0.66 | 0.77 | 0.57 | 0.235 |

## All metrics (callus, PolyT)

All 9 frozen models on the team's shared scorer. F1 is computed as 2·AP / (1 + AP); on TEST it matches 2·P·R / (P + R)
from the precision and recall below to ±0.001. Sources: E21, E23, E27, E28, E31, E32 in
[`evaluation/EXPERIMENT_LOG.md`](evaluation/EXPERIMENT_LOG.md).

**TEST: callus 5, 7, 8, 11, scored once (E31)**

| Model | AP@0.50 | F1@0.50 | AP@0.75 | F1@0.75 | precision | recall | recall S / M / L | AP@0.50 per sample 5 / 7 / 8 / 11 |
|---|---|---|---|---|---|---|---|---|
| **Wallflower (adit_v3)**: DINO, synthetic → real | **0.470** | **0.639** | 0.228 | 0.371 | 0.716 | 0.578 | 0.36 / 0.54 / 0.87 | 0.440 / 0.423 / 0.331 / 0.600 |
| combo_ens_tta: DINO + SAM averaged | 0.466 | 0.636 | **0.232** | **0.377** | 0.716 | 0.572 | 0.36 / 0.52 / 0.88 | 0.447 / 0.423 / 0.294 / 0.592 |
| adit_cpdino_real5_3scale: DINO, real only | 0.455 | 0.625 | 0.213 | 0.351 | 0.696 | 0.567 | 0.36 / 0.53 / 0.87 | — |
| combo_harsha3_tta: SAM, synthetic → real, 3-scale + flips | 0.451 | 0.622 | 0.214 | 0.353 | 0.671 | 0.578 | 0.36 / 0.53 / 0.89 | — |
| pratham_fr_real_e100_s2: SAM, real only | 0.449 | 0.620 | 0.225 | 0.367 | 0.691 | 0.561 | 0.35 / 0.51 / 0.87 | — |
| combo_harsha3: SAM, synthetic → real, 3-scale | 0.444 | 0.615 | 0.203 | 0.337 | 0.652 | 0.583 | 0.35 / 0.54 / 0.89 | — |
| team4_cal_then_real_both_s0: SAM, synthetic → real | 0.442 | 0.613 | 0.212 | 0.350 | 0.697 | 0.546 | 0.29 / 0.50 / 0.89 | — |
| samarth_v2: SAM, real, merge + cleanup | 0.409 | 0.581 | 0.193 | 0.324 | 0.636 | 0.534 | 0.33 / 0.49 / 0.79 | 0.417 / 0.371 / 0.259 / 0.484 |
| stock Cellpose-SAM (baseline) | 0.173 | 0.295 | 0.076 | 0.141 | 0.475 | 0.214 | 0.11 / 0.20 / 0.32 | 0.134 / 0.170 / 0.079 / 0.242 |

**VAL: callus 1 + 2 (used to choose models and settings, so optimistic)**

| Model | AP@0.50 | F1@0.50 | AP@0.75 | F1@0.75 | AP@0.50 callus 1 / 2 | VAL → TEST |
|---|---|---|---|---|---|---|
| **Wallflower (adit_v3)** | **0.493** | **0.660** | **0.238** | **0.384** | 0.520 / 0.465 | −0.023 |
| combo_ens_tta | 0.466 | 0.636 | 0.237 | 0.383 | 0.493 / 0.438 | 0.000 |
| adit_cpdino_real5_3scale | 0.459 | 0.629 | 0.227 | 0.370 | 0.492 / 0.426 | −0.004 |
| combo_harsha3_tta | 0.468 | 0.638 | 0.223 | 0.365 | 0.503 / 0.432 | −0.017 |
| pratham_fr_real_e100_s2 | 0.448 | 0.619 | 0.226 | 0.369 | 0.464 / 0.431 | +0.001 |
| combo_harsha3 | 0.459 | 0.629 | 0.213 | 0.351 | 0.485 / 0.433 | −0.015 |
| team4_cal_then_real_both_s0 | 0.455 | 0.625 | 0.222 | 0.363 | 0.476 / 0.433 | −0.013 |
| samarth_v2 | 0.435 | 0.606 | 0.202 | 0.336 | 0.464 / 0.404 | −0.026 |
| stock Cellpose-SAM (baseline) | 0.150 | 0.261 | 0.071 | 0.133 | 0.162 / 0.137 | +0.023 |

adit_v3 reads 0.493 on the shared scorer and 0.487 on Adit's own (the card reproduces within 0.01).

**What a biologist gets, TEST (E32)**

| Model | tight / loose outline | merged or split | missed | extra | RNA in the right cell | area found | area right |
|---|---|---|---|---|---|---|---|
| **Wallflower (adit_v3)** | 34 / 24 % | 19 % | 23 % | 11 % | 61 % | **77 %** | 70 % |
| combo_ens_tta | 34 / 23 % | 17 % | 26 % | 12 % | 60 % | 78 % | 70 % |
| adit_cpdino_real5_3scale | 32 / 25 % | 22 % | 21 % | 11 % | 62 % | 76 % | 69 % |
| stock Cellpose-SAM | 10 / 11 % | 6 % | 72 % | 23 % | 21 % | 23 % | 19 % |

- **Tight / loose:** expert cells matched at IoU ≥ 0.75 / at 0.50–0.75. With merged or split and missed, these four add
  up to 100 % of expert cells.
- **Extra:** share of predicted cells that match no expert cell and are not part of a merge or split.
- **RNA in the right cell:** share of RNA molecules inside expert cells that land in the matching predicted cell.
- **Area found:** share of expert cell area in cells found at IoU ≥ 0.50. **Area right:** share the matching outline
  actually covers.

**Robustness: conditions no model trained on (E28)**

| Model | VAL | leaf (unseen organ) | zoom ×0.67 | zoom ×1.5 | robustness (mean of leaf and zooms) |
|---|---|---|---|---|---|
| **Wallflower (adit_v3)** | **0.493** | **0.367** | 0.447 | **0.471** | **0.429** |
| combo_ens_tta | 0.466 | 0.325 | **0.454** | 0.462 | 0.414 |
| adit_cpdino_real5_3scale | 0.459 | 0.336 | 0.447 | 0.461 | 0.414 |
| combo_harsha3_tta | 0.468 | 0.316 | 0.441 | 0.447 | 0.401 |
| combo_harsha3 | 0.459 | 0.316 | 0.442 | 0.431 | 0.396 |
| samarth_v2 | 0.435 | 0.343 | 0.418 | 0.418 | 0.393 |
| pratham_fr_real_e100_s2 | 0.448 | 0.336 | 0.392 | 0.440 | 0.389 |
| team4_cal_then_real_both_s0 | 0.455 | 0.306 | 0.397 | 0.435 | 0.379 |
| stock Cellpose-SAM | 0.150 | 0.248 | 0.137 | 0.159 | 0.181 |

**Train vs VAL: overfitting check** (single 3× pass, not the full pipeline, so compare these two rows with each other
only; [`pipeline/RESULTS.md`](pipeline/RESULTS.md))

| Weights | train (callus 9, 3, 4, 6, 10) | VAL (callus 1, 2) | gap |
|---|---|---|---|
| adit_v3 (synthetic → real) | 0.486 (per sample 0.435–0.521) | 0.441 | +0.045 |
| real only (same DINO base) | 0.477 | 0.431 | +0.046 |

Both drop by the same amount from train to VAL, so synthetic pretraining adds no overfitting.

## Results on every organ

AP@0.5 per organ and stain. The callus PolyT rows are validation scores (callus 1 + 2); adit_v4's 0.470 is not the
TEST 0.470 above. The other rows come from an earlier per-organ study with its own held-out samples (1–5 per organ,
[`pipeline/results/summary.md`](pipeline/results/summary.md)), whose F1 and AP@0.75 are its per-sample means, so compare
within a row, not across rows. IM = inflorescence meristem, SAM = shoot apical meristem.

| Organ (stain) | Stock Cellpose AP@0.50 | Our best AP@0.50 | F1@0.50 stock → best | AP@0.75 stock → best | Best method |
|---|---|---|---|---|---|
| **Callus (PolyT)** | 0.150 | **0.487** | 0.260 → 0.655 | 0.08 → 0.235 | adit_v3: synthetic pretraining → real fine-tune, Cellpose-DINO, multi-scale + TTA |
| Callus (PolyT), all-organs model | 0.150 | 0.470 | 0.260 → 0.639 | 0.08 → 0.232 | adit_v4: synthetic + leaf, im, sam, nodule, root warm-up → callus fine-tune |
| Callus (DAPI) | 0.119 | 0.287 | 0.209 → 0.439 | 0.076 → 0.149 | Real only |
| IM (DAPI) | 0.205 | **0.527** | 0.336 → 0.662 | 0.012 → 0.240 | Synthetic + real |
| Leaf (PolyT) | 0.075 | **0.191** | 0.140 → 0.321 | 0.044 → 0.086 | Synthetic only |
| Leaf (DAPI) | 0.104 | 0.177 | 0.188 → 0.300 | 0.060 → 0.082 | Real only |
| Nodule (DAPI + cell wall) | **0.893** | 0.893 | 0.944 → 0.944 | 0.764 → 0.764 | Stock Cellpose (fine-tuning lowered it to 0.55–0.65) |
| Root (cell wall) | — | — | — | — | Not scored; used only as warm-up data |
| SAM (cell wall) | — | — | — | — | Not scored; used only as warm-up data |

## Pipeline

```
3D labelled meshes (MorphoGraphX) ──virtual slices, random angles──► 2D cell masks (exact labels)
        │
        ▼
layered renderer: cytoplasm, vacuoles, walls, nuclei → blur → camera noise
calibrated to real image statistics, optional GAN refiner (pix2pix)
        │
        ▼
synthetic PolyT/DAPI + mask pairs ──pretrain──► Cellpose ──fine-tune on real crops──► model
        │
        ▼
multi-zoom inference (2×–6×, giant-cell pass) ──► shared scorer on VAL, then TEST once
```

## What's where

| folder | what |
|---|---|
| [`RESULTS.md`](RESULTS.md) | the curated numbers, in story order, each with its source |
| [`figures/`](figures/) | number-only story charts + `make_story_figs.py` (every number sourced in comments) |
| [`pipeline/`](pipeline/) | the code behind the final model: 3D slicing (`src/slicing.py`), calibrated generator (`src/synth.py`, `scripts/calibrate.py`), GAN refiner (`scripts/train_refiner.py`), training (`training_runs/scripts/`), and **Wallflower** itself (`final_model/`: card + `predict.py`) |
| [`evaluation/`](evaluation/) | **the shared scorer** behind every headline number: model cards (`psi/card.py`), verify/TEST gate (`job9.py`), robustness on leaf + zoom (`job11.py`), area/RNA/error analysis (`job12.py`); full experiment log in `EXPERIMENT_LOG.md` (E01–E32) |
| [`experiments/renderer_calibration_two_stage/`](experiments/renderer_calibration_two_stage/) | renderer v1–v3, statistics-range calibration, difficulty probe, synthetic → real two-stage training, giant-cell two-pass merge |
| [`experiments/synthetic_dose_and_labels/`](experiments/synthetic_dose_and_labels/) | controlled synthetic-dose study, labels-vs-synthetic curve, failure analysis, leaf experiment |
| [`bonus_alignment/`](bonus_alignment/) | bonus track: re-stacking serial sections |

## Reproduce

- **Segment an image with Wallflower:** see `pipeline/final_model/README.txt`.
  `python predict.py --polyt callus_<n>_polyt.tif --out callus_<n>_pred.tif`. The weights (1.2 GB) are in the team's
  Google folder, not on GitHub.
- **Score a model:** write a card (`evaluation/final_candidates/README.md`), then run `job9.py` to verify it on VAL.
  A card that doesn't reproduce its expected VAL number within 0.01 is flagged. TEST runs once, logged, and refuses any
  card edited after its check.
- **Charts:** `python figures/make_story_figs.py`.
- Seeds are fixed throughout; the data split is in `pipeline/splits.json` and `evaluation/psi/splits.py`.

## Live demo (website)

**Running at https://productive-animation-breach-lib.trycloudflare.com/**, served from a team laptop during the event
(the address changes if the server restarts).

The interactive site (Segment / Generate / Compare / Results / Story, with a 3D callus you can cut anywhere) lives on
branch [`samarth-redesign`](https://github.com/samarthdshah/PSI26-Hackathon/tree/samarth-redesign/samarth); setup in
[`DEMO.md`](https://github.com/samarthdshah/PSI26-Hackathon/blob/samarth-redesign/samarth/DEMO.md). It shows real
images, so it stays off this branch.

## Team

| | contribution |
|---|---|
| **Adit** | Cellpose-DINO backbone, calibrated generator + GAN refiner, multi-zoom inference, **Wallflower** |
| **Harsha** | mesh slicing + renderers, calibration, synthetic → real two-stage training, giant-cell two-pass, bonus alignment, 3D frontend |
| **Pratham** | baselines, controlled synthetic-dose study, annotation curve, failure analysis, leaf experiment |
| **Samarth** | shared scorer + model cards (9 models on one ruler, pre-registered pick), 3 % study, robustness suite, area/RNA analysis, website |

Full working history lives on the team's other branches; this branch is the curated copy.
Compute: team VMs (T4), Hazel (L40S), Brev A100, H100, AWS.
