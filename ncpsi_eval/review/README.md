# Sprint review package (synthetic-data sprint, 2026-10-24)

Local copy of the Hazel outputs, refreshed every 10 min. Results table: `tables/sprint_report.md`
(rebuilt from Hazel by `sprint_report.py`). Full write-up: `../EXPERIMENT_LOG.md`, section 7 "Sprint".

Renderer names: **real** = hand-labelled TRAIN crops (callus 9, 3, 4 at 3x); **old v4** = `render.py`
(the renderer used in all earlier experiments); **new v5** = `render_cal.py`, calibrated on measured TRAIN
statistics; **hard** = v5 with low-wall-contrast cells over-sampled; **cal_cN** = v5 calibrated and mesh-sliced
from ONLY callus N (phase 4 one-specimen sets; `cal_c934` = all three).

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
