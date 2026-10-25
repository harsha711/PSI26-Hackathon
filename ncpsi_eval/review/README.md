# Sprint review package (synthetic-data sprint, 2026-10-24)

**For the presentation start with `PRESENTATION_BRIEF.md`** (story, every experiment with numbers, pitfalls, image
index, contributions, cheat sheet). All results in one place: `RESULTS_ALL.md`. New figure sets (2026-10-25):
`figs/showcase/models_callus_val12/` (stock / ours / ours + Adit's inference / Adit v3 on VAL 1 + 2, grid + every pair
+ whole samples), `figs/showcase/leaf_heldout/` (held-out leaf models), `figs/showcase/synthetic_renderers/` (real /
old v4 / new v5 variants on the same masks, grid + every pair, all 18 TRAIN crops). Samarth's figures:
`../../../samarth/` (= `PSI_Hackathon/samarth/`). Tables: `tables/sprint_new_report.md` (new inference techniques), `tables/leaf_report.md` (leaf).

Local copy of the Hazel outputs, refreshed every 10 min. Results table: `tables/sprint_report.md`
(rebuilt from Hazel by `sprint_report.py`). Full write-up: `../EXPERIMENT_LOG.md`, section 7 "Sprint".

Renderer names: **real** = hand-labelled TRAIN crops (callus 9, 3, 4 at 3x); **old v4** = `render.py`
(the renderer used in all earlier experiments); **new v5** = `render_cal.py`, calibrated on measured TRAIN
statistics; **hard** = v5 with low-wall-contrast cells over-sampled; **cal_cN** = v5 calibrated and mesh-sliced
from ONLY callus N (phase 4 one-specimen sets; `cal_c934` = all three).

## 0. Presentation slides (`figs/presentation/`, 16:9 PNG, 2000 x 1125; rebuilt by `make_figures.py`)
Headline numbers use the TEAM protocol (strict team evalkit, VAL callus 1 + 2); slides 06-08 also show all 4 VAL.
| Slide | File | Talking point |
|---|---|---|
| 1 | `01_task_data_split.png` | The task, a real crop with hand-drawn masks, the frozen split (TEST sealed) and the strict metric |
| 2 | `02_baseline_vs_finetuned.png` | Stock Cellpose 0.15-0.19 -> our real-only 0.446 (100 ep) / 0.458 (200 ep), above the team's best 0.450 |
| 3 | `03_training_length_inference.png` | 200 epochs is the sweet spot on VAL 1 + 2; 2x + 3x merged inference beats single-scale and the team two-pass |
| 4 | `04_renderer_side_by_side.png` | Real vs old renderer vs calibrated renderer on the same mask |
| 5 | `05_realism.png` | Calibrated renderer: distance to real 3.9 -> 0.7, stock-Cellpose AP on fakes 0.68 -> 0.42 (real 0.17): closer but still easier |
| 6 | `06_all_arms_paired_differences.png` | Every synthetic and extra-tissue arm vs real-only, paired by seed: nothing clears the noise |
| 7 | `07_annotation_efficiency.png` | 1 / 2 / 3 labelled specimens with and without synthetic: a second real specimen beats synthetic |
| 8 | `08_one_specimen_pairs.png` | Per specimen: callus 3 gains only on VAL 6 + 10, callus 4 loses; no reliable gain |
| 9 | `09_failure_analysis.png` | Where models fail (LOSO on TRAIN): small cells merged/missed, medium cells with faint elongated walls |
| 10 | `10_summary.png` | What we found, in six lines |
Comparison images for slides: `figs/presentation/comparisons/` - `1_real_vs_old_vs_new/` (18 TRAIN crops),
`2_all_renderer_variants/` (6 crops x 6 renderers incl. hard-case, failure-targeted, own-specimen),
`3_val_predictions/` (VAL callus 1 + 2, 3 densest windows each: image, ground truth, real-only and +10% synthetic
predictions, green = correct cell, red = false positive). Note: the predictions use seed 0, which is the 10% arm's
best seed (+0.018 on VAL 1 + 2; mean over 3 seeds +0.002): do not present them as evidence that 10% helps.
Backup / visual verification: `figs/side_by_side/00..17_*.png` (each real TRAIN crop: real / v4 / v5 on the same mask,
full crop + the 256 px patch Cellpose trains on).

## 1. Start here
| File | What it shows |
|---|---|
| `figs/paired_real_v4_v5.png` | Same real mask, three renderings: real crop / old v4 / new v5, DAPI and PolyT (6 crops) |
| `figs/sheets/compare_real_old_v4_new_v5_new_v5_hard.png` | 6 random tiles each of real, old v4, new v5, v5 hard (tile = DAPI, PolyT, composite + mask outlines) |
| `figs/annotation_efficiency.png` | AP@0.5 on real VAL vs number of labelled specimens, real-only vs real + synthetic (rebuilt as results arrive) |
| `tables/sprint_report.md` | All results: phase 3 (low dose), both-kit table, phase 4 (annotation efficiency), per-sample |

## 2. Contact sheets (`figs/sheets/`)
Per set: `<set>_random.png` (24 random), `<set>_representative.png` (stock-Cellpose AP nearest the set median),
`<set>_hard.png` (lowest stock-Cellpose AP: the hardest images), `<set>_full_0..2.png` (full-size DAPI, PolyT,
composite, composite + mask).
| Set | Files |
|---|---|
| Real TRAIN crops | `real_train_*` |
| Old v4 on mesh slices / on real masks | `mesh_plant_ds3_*` / `pilot_plant_ds3_*` |
| New v5, all 3 specimens | `cal_c934_*` |
| New v5 hard-case | `cal_hard_c934_*` |
| New v5 from one specimen | `cal_c3_*`, `cal_c9_*`, `cal_c4_*` (for v5 sets "representative/hard" use render settings, no stock score) |

## 3. Raw samples (`samples/<set>/`)
4 image + mask pairs per set, as used in training: `*_img.tif` = 2-channel uint16 [DAPI, PolyT],
`*_img_masks.tif` = instance labels (0 = background). Open in Fiji (Image > Color > Make Composite).
Sets: `real_train`, `old_v4_mesh`, `old_v4_pilot`, `new_v5_c934`, `new_v5_hard`, `new_v5_c3`, `new_v5_c9`,
`new_v5_c4` (+ `new_v5_targeted` once phase 5 renders).

## 4. Realism tables (`tables/`)
| File | What |
|---|---|
| `realism.csv` | Stock cpsam_v2 (fixed reference model) scored on each set's own masks: real 0.171, old v4 mesh 0.681, new v5 0.422, v5 hard 0.440 AP@0.5 |
| `realism/c934_summary.md` | Per-cell and per-image statistics vs real TRAIN (distance 0 = same distribution): image-level old v4 3.89, new v5 0.70 |
| `realism/c3_summary.md` ... `c34_summary.md` | Each one/two-specimen v5 set vs its own specimens |
| `results_sprint.csv` | Lenient evaluate.py rows (diagnostic kit) for every sprint model |
