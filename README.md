# Team 4: synthetic images that teach Cellpose to see plant cells

**PSI Hackathon 2026, Advanced Track (NC State).** We turn 3D plant-tissue meshes into labelled synthetic PolyT/DAPI
microscopy images, use them to train Cellpose, and measure whether that helps on **real** images.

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

**How we score:** AP@0.5 = TP / (TP + FP + FN) on whole 12,000² samples at full resolution. A cell counts only if it
overlaps the expert outline by at least half. This is stricter than F1 (0.470 AP = 0.64 F1), and the same predictions
score 0.73 on the easiest tiles. Full explanation: [RESULTS §0](RESULTS.md#0-how-we-score-and-why-our-numbers-look-low).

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
