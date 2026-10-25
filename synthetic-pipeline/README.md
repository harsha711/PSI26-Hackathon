# Synthetic plant microscopy from cell masks

> **Final results (team split, final candidate adit_v3, validation AP@0.5 0.487 vs stock 0.150): see [RESULTS.md](RESULTS.md).**
> The split table below is from an earlier phase; the team split in RESULTS.md supersedes it.

PSI Hackathon 2026, Advanced Track. We generate synthetic DAPI / PolyT images from
labelled plant-cell masks (including virtual sections of 3D tissues), use them to
fine-tune Cellpose-SAM, and measure the effect on **held-out real images**.

```
3D labelled tissue ──virtual sectioning──► 2D masks ──procedural generator──► synthetic image/mask pairs
   (meshes, volumes)                          + real train masks   (ABC-calibrated)        │
                                                                                          ▼
                                     real TEST images ◄──evaluate── fine-tuned Cellpose ◄──┘
```

## Data splits (no leakage)
`splits.json` fixes train/test samples per organ. Test samples are never used to
render synthetic data, calibrate the generator, tune parameters, or train.

| organ | test samples | channels | eval downscale |
|---|---|---|---|
| callus | 3, 4, 8, 11 | PolyT, DAPI (+ transcripts) | 4x |
| im | 3, 5, 8, 11, 13 | DAPI | 2x |
| nodule | 3 | DAPI + cell wall | 1x |

The downscale factor puts the median cell at ~25-45 px, Cellpose's working range. For callus
it was chosen by a sweep on **train** samples only (`results/baseline_sweep_train.csv`).

**Scoring.** Instance matching at IoU 0.5 and 0.75 (Cellpose `metrics.average_precision`).
Manual masks do not cover every cell in the tissue, so predicted cells lying mostly outside the
annotated region are excluded from scoring (`src/evaluate.py: restrict_to_envelope`).

## Pipeline
| step | code | what it does |
|---|---|---|
| 1 | `scripts/eval_cellpose.py` | stock Cellpose baseline (train sweep, then test) |
| 2 | `scripts/real_stats.py`, `src/stats.py` | realism statistics of real images: radial intensity profile (wall to centre), between-cell variability, background ratio, sharpness, histogram |
| 3 | `src/synth.py` | procedural generator: walls, cytoplasm, vacuoles, nuclei, granular fill, debris; then haze, background glow, uneven illumination, tile seams, stitching gaps, PSF blur, Poisson + read noise; optional synthetic transcripts |
| 4 | `scripts/calibrate.py` | rejection ABC: 2000 random parameter draws per organ rendered on real train-mask crops; keep the 10% whose statistics best match the real image of the same crop |
| 5 | `src/slicing.py`, `scripts/make_mask_bank.py` | ~1300 virtual sections of 20 label volumes and 31 meshes at random positions/orientations, scaled to the target cell size |
| 6 | `scripts/build_dataset.py` | 512 px image/mask tiles: 60% from 3D sections, 40% from real train masks |
| 7 | `scripts/train.py` | fine-tune `cpsam` (100 epochs x 400 images, lr 1e-5) |
| 8 | `scripts/run_queue.sh`, `scripts/report.py` | all experiments, then `results/summary.md` and plots |

## Experiments
| id | training data | question |
|---|---|---|
| A | none (stock `cpsam`) | baseline |
| B | calibrated synthetic | do synthetic pairs alone help on real images? |
| C | calibrated synthetic + real train | do they add to real annotations? |
| D | real train tiles | how far do real annotations go alone? |
| E | uncalibrated synthetic (prior ranges) | does ABC calibration matter? |
| F | naive outlines + noise | does biological realism matter? |
| G-J | calibrated, minus optics / nuclei / artefacts / vacuoles | which realism components matter? |
| A_tx, K, L | PolyT + transcript density (callus) | do transcripts help segmentation? |

## Reproduce (on the GPU box)
```bash
python scripts/eval_cellpose.py --split train --factors 2 4 8 --channels polyt dapi polyt+dapi --tag stock-sweep
for o in callus im nodule; do python scripts/calibrate.py $o --n 2000 --keep 0.1; done
python scripts/make_mask_bank.py
bash scripts/build_all.sh            # all training sets
bash scripts/run_queue.sh            # train + evaluate every experiment
python scripts/report.py             # results/summary.md, results/test_ap_bars.png
```
Data is expected under `/ephemeral/hackathon-data`, work files under `/ephemeral/work`.
