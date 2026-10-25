# Presentation brief: Pratham's contribution (PSI Hackathon, Team 4)

**For:** an assistant building Pratham's slides, which go into the team's deck as his contribution, for the judges
(plant-biology and ML researchers). Everything needed is here: the story, every experiment with its numbers,
the pitfalls, and which image to use for which point. State: 2026-10-25 05:30 EDT. Judging: rubric 11:30, talks 13:00.

Ground rules for the slides:
- Headline metric = the team's **strict evalkit**: AP@0.5 = TP / (TP + FP + FN), whole samples, native resolution,
  every predicted cell counts. Higher is better; 1.0 = perfect.
- **Team comparisons use VAL callus 1 + 2 only** (the team's validation set). Adit trained on callus 6 and 10, so
  numbers that include VAL 6 / 10 cannot be compared with his. "All 4 VAL" (1, 2, 6, 10) is our internal number.
- ± = standard deviation over 3 seeds. One seed is marked "1 run". Differences under ~0.01 are noise.
- TEST callus (5, 7, 8, 11) was never scored by us. Leaf was used only in the user-approved leaf experiment (section 6).
- Never present a synthetic-data gain: we did not find one that replicates (that is a finding, not a failure).

---

## 0. Suggested slide outline (8-10 slides inside the team deck)
| # | Slide | Key message | Image (section 9) |
|---|---|---|---|
| 1 | My role | evaluation + compute + synthetic-data study + inference + leaf | `figs/presentation/12_contributions_conclusions.png` |
| 2 | Doing it right: protocol | strict metric, frozen split + code guard, 3 paired seeds, TEST sealed; the lenient-metric and VAL-overlap pitfalls | `figs/presentation/01_task_data_split.png` |
| 3 | Fine-tuning works | stock 0.19 -> ours 0.44 / 0.46 (VAL 1 + 2) | `figs/presentation/02_baseline_vs_finetuned.png` + a `models_callus_val12/pairs/stock_vs_ours200/` image |
| 4 | A better synthetic renderer | measured, calibrated v5: distance to real 3.9 -> 0.7 | `figs/showcase/synthetic_renderers/grid/` (one crop) or `pairs/real_vs_v4_old` + `pairs/real_vs_v5`; `figs/presentation/05_realism.png` |
| 5 | Does synthetic help? No (honestly) | every arm within noise; one seed fooled us once | `figs/presentation/06_all_arms_paired_differences.png` |
| 6 | Labels beat synthetic volume | 1 / 2 / 3 specimens: a second real specimen > any synthetic | `figs/presentation/07_annotation_efficiency.png` |
| 7 | Inference engineering | + Adit's multi-scale + TTA: 0.458 -> 0.483, close to Adit v3 0.487 with a smaller backbone and 3 specimens; 5 new ideas tested, none helps | `models_callus_val12/grid/callus_1_w3.png` (all models), `pairs/ours200_adit_vs_adit_v3/` |
| 8 | Leaf: one labelled leaf doubles accuracy | 0.21 -> 0.44; other tissues don't help | `figs/showcase/leaf_heldout/grid/` |
| 9 | What we learned / next steps | small cells are the remaining error; targeted labelling is the lever | `figs/presentation/09_failure_analysis.png` |

## 1. The story in one paragraph

The hackathon asked whether synthetic microscopy images can improve Cellpose-SAM cell segmentation of real plant
tissue (callus, stained DAPI + PolyT). We built a leak-proof evaluation (frozen split, code guard, the team's strict
metric), fine-tuned Cellpose-SAM on three hand-labelled callus specimens (stock 0.19 -> 0.44-0.46 AP@0.5 on VAL 1 + 2),
then built a much more realistic synthetic-image renderer calibrated on measured statistics of real tissue (distance
to real 3.9 -> 0.7). In carefully controlled experiments (3 paired seeds, matched training steps, decision rules fixed
before results) synthetic images did **not** improve real-tissue segmentation at any dose, and did not replace a
labelled specimen. The gains that did replicate came from labelled data, longer training and inference engineering:
our model with Adit's multi-scale inference reaches 0.483 on VAL 1 + 2, close to the team's best DINO model (0.487-0.493)
with a smaller backbone and fewer labelled specimens. Finally, a new leaf experiment showed that one labelled leaf
specimen doubles accuracy on an unseen leaf (0.21 -> 0.44), while extra tissues (IM, SAM) do not help.

## 2. Task and data

| | |
|---|---|
| Task | Instance segmentation of plant cells in large 2D microscopy images (callus: 12,000 x 12,000 px) |
| Stains | DAPI (nuclei / walls) + PolyT (RNA, outlines the cytoplasm) |
| Model | Cellpose-SAM (`cpsam`, ViT-L SAM encoder), Cellpose 4.2.1.1; fine-tuned with the official recipe (lr 1e-5, wd 0.1, batch 1) |
| Labelled callus | 11 specimens with hand-drawn masks (confirmed by the organizers) |
| Other organs | IM (13, automatic masks), SAM (2, likely manual), nodule (3, unusable), root (3D stacks only), leaf (2) |
| Our split (frozen, `split.json` + `split.lock`) | TRAIN callus 9, 3, 4 (+ other organs) - VAL callus 1, 2, 6, 10 - TEST callus 5, 7, 8, 11 + leaf |
| Scale problem | callus cells are 111-173 px across (up to 590 px); Cellpose-SAM likes 7.5-120 px, so images are shrunk 3x ("3x") |
| Training data | 18 crops of 1,024 px at 3x (callus 9: 7, callus 4: 7, callus 3: 4) |
| Compute | NC State Hazel HPC (L40S, H200, RTX 6000 Pro, H100), moved from the shared hack04 VM (1 T4 for 4 people) |

## 3. Evaluation protocol (our first contribution)

- **Strict team evalkit** (`team_eval.py` wraps an unchanged copy of the team's `evalkit.py`): whole samples,
  prediction upsampled to native resolution, every predicted cell counts, size bins small < 5,000 px², medium
  5,000-100,000, large > 100,000 (native).
- **Inference "team two-pass":** run at 3x and 6x; big cells (>= 50,000 px²) from 6x replace the 3x cells inside them.
- **Leakage guard (`guard.py`)**: frozen split (hash lock), no val/test sample or near-copy in training, synthetic sets
  must list every real sample they were calibrated on, TEST only with `--final` and logged.
- **Seeds and budgets:** every comparison = same recipe, same 10,000 optimizer steps, 3 paired seeds (same seed =
  same patch draws), rules for "promising -> more seeds" fixed before results.
- **Pitfall found early:** our first metric (`evaluate.py`, 18 windows, predictions outside the labels ignored) was
  lenient: 0.47 there vs ~0.44 strict. All headline numbers use the strict kit; lenient kept only as a diagnostic.
- **Pitfall flagged by the team:** our early headline averaged VAL 1, 2, 6, 10; the team uses 1 + 2. All team
  comparisons were redone on 1 + 2.

## 4. Experiments and results (chronological)

### 4.1 Baseline vs fine-tuning (VAL 1 + 2, strict)
| Model | AP@0.5 |
|---|---|
| Stock Cellpose-SAM (3x single pass, team's number) | 0.150 |
| Stock Cellpose-SAM, team two-pass (our run) | 0.186 |
| **Ours: real-only, 100 epochs, team two-pass** (final-model rule) | **0.440 ± 0.001** |
| Ours: real-only, 200 epochs, ds2 + ds3 merge | **0.458 ± 0.005** |
| Real-only 300 epochs | 0.442-0.443 (overfits the 18 crops) |
All 4 VAL: 100 ep 0.475 ± 0.003; 200 ep 0.469; 300 ep 0.464. Fine-tuning on 3 specimens roughly triples stock.

### 4.2 Synthetic data, round 1 (renderer v1-v4, mesh slices)
- Renderer `render.py` (v1 -> v4): plant-aware drawing (filled small cells, rim-only big cells, DAPI walls, nuclei,
  clumps, haze, tile vignetting, stitching seams, blur, Poisson + read noise), calibrated on TRAIN only.
- Mesh slicer: 318 virtual sections from 3D meshes of 20 IM tips, SAM 1-2 and root (callus mesh held back, leaf never).
- Results (all 4 VAL, older lenient/strict mix): synthetic alone beats stock (0.29 vs 0.17: the fakes carry signal);
  50% synthetic mixing, plant-aware or naive, real or mesh shapes: within noise (0.468-0.480 vs 0.472-0.474);
  two-stage (synthetic pretrain 100 ep -> real 100 ep) ties real-only (0.475 ± 0.002 vs 0.475 ± 0.003).
- **Realism check (organizer hint):** stock Cellpose finds v4 fakes far easier than real tissue (AP 0.68 vs 0.17).

### 4.3 Synthetic data, round 2: the calibrated renderer v5 (sprint "make synthetic data useful")
**Renderer v5 (`render_cal.py`)**, everything measured on TRAIN crops only (`realism_stats.py`):
- per image: a real reference crop sets blur, noise, illumination, background and raw range;
- per cell: a joint appearance vector (interior brightness, wall ridge, texture, broken-wall fraction, both stains)
  copied from a size-matched real cell, spatially ordered by a smooth field (regional brightness);
- broad measured wall profile (real walls are flat ~4 px inside the outline, then fall slowly; v4 drew thin lines);
  wall gain solved so the median ridge matches the reference; noise topped up to the reference level;
- geometry: half warped real masks (rotation, anisotropic scale, shear, elastic), half mesh slices.
- Iterations v5.0-v5.4 fixed patchwork, speckle and black outlines.

| Realism (TRAIN only) | Stock Cellpose AP on the set | Distance to real, per image | per cell |
|---|---|---|---|
| Real train crops | 0.171 | 0 | 0 |
| Old v4 (mesh slices) | 0.681 | 3.89 | 1.47 |
| **New v5 calibrated** | **0.422** | **0.70** | **0.92** |
| New v5 hard-case | 0.440 | 0.73 | 0.45 |
Reading: v5 is 5x closer to real by the image statistics and much harder for stock Cellpose, but still easier than
real tissue (it looks blotchy at the 256 px patch scale Cellpose trains on).

**Mixing experiments** (all 3 specimens, 10,000 steps, synthetic patches replace real ones; paired vs real-only):
| Arm | VAL 1 + 2 (two-pass) | Paired Δ VAL 1 + 2 | All 4 VAL paired Δ |
|---|---|---|---|
| Real-only 100 ep | 0.440 ± 0.001 | - | - |
| + 10% v5 | 0.443 ± 0.013 | +0.002 ± 0.014 (1/3 up) | -0.002 ± 0.010 (seed 0 alone: +0.010, did not replicate) |
| + 25% v5 | 0.439 ± 0.006 | -0.001 ± 0.005 | -0.004 ± 0.003 (0/3 up) |
| + 25% failure-targeted v5 | 0.436 ± 0.009 | -0.004 ± 0.010 | -0.007 ± 0.007 (0/3 up) |
| + 25% hard-case v5 (1 run) | 0.422 | -0.017 | -0.009 |
| + 25% old v4 (1 run) | 0.437 | -0.002 | +0.000 |
Rescored with ds2 + ds3 inference: +0.003 / +0.002 / -0.001 (still noise).

**Annotation efficiency** (can synthetic replace labels? 1 / 2 / 3 labelled specimens, v5 calibrated on the SAME
specimens only, 3 paired seeds; VAL 1 + 2):
| Labelled specimens | Real-only | + 25% synthetic | Paired Δ |
|---|---|---|---|
| 1 (mean of callus 3, 9, 4) | 0.416 | 0.411 | -0.006 |
| 2 (mean of 3 pairs) | 0.435 | 0.432 | -0.003 |
| 3 | 0.440 | 0.439 | -0.001 |
A second labelled specimen adds ~+0.02-0.03; synthetic adds ~0. On all 4 VAL, callus 3 alone gained +0.016 ± 0.007
(3/3 seeds) but that came from VAL callus 10 and vanishes on VAL 1 + 2; callus 4 alone lost (-0.018 on 1 + 2).

**Failure analysis** (leave-one-specimen-out on TRAIN): 78% of small cells and 42% of medium cells are not found;
missed medium cells are smaller, more elongated, less convex and have flatter walls. Over-sampling such cells in
synthetic data (failure-targeted, hard-case) made things slightly worse.

### 4.4 Extra REAL tissue (not synthetic)
Callus + 25% IM + SAM crops (channel-harmonised into the DAPI / PolyT slots, scale-matched), 3 seeds: VAL 1 + 2
+0.002 ± 0.011, all 4 VAL -0.003. Nodule excluded before training (blank / saturated images, sparse labels).

### 4.5 Inference engineering (no retraining)
Ported Adit's inference (`predict.py`) to our 2-channel Cellpose-SAM checkpoints (`infer_ms.py`): 4 scales (3x, 6x,
4x, 2x) merged on the 2x grid, test-time augmentation (TTA), optional CLAHE contrast input.
| VAL 1 + 2 | 100 ep checkpoint | 200 ep checkpoint |
|---|---|---|
| team two-pass | 0.441 | 0.458 |
| Adit multiscale | **0.469** | 0.472 |
| + TTA | 0.462 | **0.483** |
| + TTA + CLAHE | 0.467 | 0.482 |
Gain comes from medium-cell recall (0.51 -> 0.56-0.59); small-cell recall barely moves. One checkpoint per row; the
200 ep checkpoint was the best of 3 seeds on VAL 1 + 2, so 0.483 is somewhat optimistic.

**Five new inference ideas on top of Adit's** (`infer_new.py`, settings fixed before the run, 2 checkpoints):
shifted-grid flow averaging, confidence-aware fusion across scales, cross-scale splitting of merged cells, flow-field
fusion across scales, PolyT-only-model cells, plus a native-resolution pass for small cells. Result: none beats Adit's
inference beyond noise (best +0.001 on average); flow fusion breaks large cells (-0.05); small cells are not found
at any resolution, so they are a model/data limit, not an inference one. Full table: `tables/sprint_new_report.md`.

### 4.6 Team comparison (VAL 1 + 2, strict; other rows from the team's table)
| Model | Backbone | Labelled specimens | AP@0.5 VAL 1 + 2 |
|---|---|---|---|
| Adit v3 (synthetic pretrain -> real, 4 scales + TTA + CLAHE) | Cellpose-DINO ViT-L | 5 (9, 3, 4, 6, 10) | 0.487-0.493 (1 run) |
| **Ours 200 ep + Adit's inference** | Cellpose-SAM | 3 | **0.483** (1 checkpoint) |
| combo_harsha3_tta / team ensemble | team | - | 0.468 / 0.466 |
| **Ours 100 ep + Adit's inference** | Cellpose-SAM | 3 | **0.469** |
| Adit pre-v1 (real only, DINO) | DINO | 5 | 0.459 |
| **Ours real-only 200 ep (ds2 + ds3)** | Cellpose-SAM | 3 | **0.458 ± 0.005** (3 seeds) |
| Harsha | team | - | 0.455 |
| **Ours real-only 100 ep (two-pass)** | Cellpose-SAM | 3 | **0.440 ± 0.001** |
| samarth_v2 | team | - | 0.435 |
| Stock Cellpose-SAM | - | 0 | 0.150 |
Why Adit is higher (his own ladder): Cellpose-SAM 0.409 -> DINO backbone 0.431 -> 3-scale + TTA 0.464 -> 2x/4x +
CLAHE 0.481 -> synthetic pretraining 0.487 (+0.006, one seed, "about seed noise" in his words). His model also saw
two more labelled specimens and his inference rules were chosen on VAL 1 + 2, so this is not a like-for-like
comparison (do not present it as one).

## 5. Pitfalls and lessons (good material for a "what we learned" slide)

**Methodology**
1. A lenient metric flattered us by ~0.03: predictions outside the labelled area count as errors in the official
   metric. Lesson: adopt the judges' metric first.
2. One favourable seed fooled us once: +10% synthetic gave +0.010 (all 4 VAL) / +0.018 (VAL 1 + 2) on seed 0 and
   -0.006 / -0.009 on seeds 1-2. Lesson: 3 paired seeds before believing a 0.01 effect.
3. A gain can live in one validation sample: callus 3 + synthetic +0.016 came from VAL callus 10 only.
4. Validation overlap with teammates' training: Adit trained on VAL 6 and 10, so only VAL 1 + 2 is a fair comparison.
5. Realism != usefulness: the renderer became 5x closer to real by statistics, yet the segmentation gain stayed 0.
6. "Harder" synthetic data (over-sampling failure-like cells) hurt slightly: fakes of hard cells are not the same as
   hard real cells.
7. Training longer overfits 18 crops (100 -> 300 epochs: 0.475 -> 0.464 on all 4 VAL).
8. Small cells are the main error and no inference trick recovers them: they need labels.

**Engineering (Hazel / Cellpose)**
1. Leaf masks are 30 MB on disk but 16-19 GB decoded: wrote a strip reader that decodes one row band at a time.
2. Cellpose silently ignores per-image sampling weights when `nimg_per_epoch` equals the number of images: mixing
   ratios would have done nothing; `train.py` now refuses that combination.
3. Cellpose reseeds numpy every epoch: "repeat" runs drew identical patches until we added a seed offset.
4. `np.unique(return_index=True)` gave wrong first indices on uint16/uint32 masks in this env: our mask-provenance
   check first said 9 hand-drawn callus masks were Cellpose output; fixed with a strip-wise int64 method.
5. Cellpose-DINO hides a failed `import dinov3`; the model build fails later (we did not install it; Samarth later
   vendored it for the team).
6. GPU holds: `srun --overlap` steps got 1 CPU each, so 7 training runs sat at 0% GPU for 75 min; fixed with explicit
   CPUs per step. Killing a tmux driver hung up its `srun` children (lost 3 runs): launch with `nohup`.
7. Shared GPU queues: the `gpu` QOS pool was full for days; we ran everything as 2-hour `short_gpu` jobs spread over
   L40S / H200 / RTX 6000 Pro, ~15-25 min per model, with a task queue so whichever GPU starts takes the next job.

## 6. New: the leaf experiment (user-approved use of the leaf test organ, 2026-10-25)
Question: our callus model scores poorly on leaf; can callus + leaf, or "everything in one" model, fix that?
- Leaf: 2 labelled specimens, each ~45,000 x 95,000 px; leaf cells are bigger (median 180-188 px vs callus 118), so
  leaf is shrunk 5x instead of 3x; only 13-14% of each leaf is labelled; label ids are in drawing order (not raw
  Cellpose output).
- Design (fixed before any score): 2-fold (train on one leaf, score the other), 12 fixed 6,000 px blocks per leaf,
  strict scoring, same 100-epoch recipe, equal patch share per organ, 3 seeds; callus split untouched.
| Model | Held-out leaf AP@0.5 | Callus VAL 1 + 2 | Callus all 4 VAL |
|---|---|---|---|
| Stock Cellpose-SAM | 0.063 | 0.186 | 0.224 |
| Callus only (our model) | 0.210 ± 0.004 | 0.440 | 0.475 |
| Callus + IM + SAM (no leaf) | 0.215 ± 0.002 | 0.442 | 0.472 |
| **Callus + one leaf (50/50)** | **0.444 ± 0.003** | 0.434 | 0.468 |
| Everything in one (callus + IM + SAM + leaf) | 0.432 ± 0.005 | 0.433 | 0.460 |
Findings: our callus model already transfers to leaf (3x stock); other tissues do not help leaf; one labelled leaf
specimen doubles held-out leaf accuracy (medium-cell recall 0.14 -> 0.45, large 0.66 -> 0.93) at a small callus cost
(-0.006); "everything in one" is slightly worse than callus + leaf. Small leaf cells stay unsolved. Caveats: only 2
leaf specimens; leaf is no longer a sealed test organ.

## 7. Conclusions (what to say to the judges)
1. Fine-tuning Cellpose-SAM on 3 hand-labelled specimens triples stock accuracy on unseen callus (0.15-0.19 -> 0.46).
2. We can make synthetic tissue images much more realistic by measuring real tissue (distance 3.9 -> 0.7), but in
   controlled, replicated experiments they did not improve real-tissue segmentation and did not replace labels.
3. Labels beat synthetic volume: one more labelled specimen is worth more than any synthetic recipe we tried, on
   callus and on leaf (one leaf specimen doubles leaf accuracy).
4. Inference engineering (multi-scale + TTA) is a cheap, real gain (+0.025) and brings our smaller Cellpose-SAM model
   within ~0.005-0.01 of the team's best DINO model.
5. The remaining error is small cells, which no inference trick fixes: the next lever is targeted labelling.

## 8. Pratham's contributions (for the team deck)
- Evaluation and leakage prevention: frozen split + code guard, strict team evalkit on whole samples, TEST never
  scored by us, all comparisons with matched step budgets and 3 paired seeds, decision rules fixed in advance.
- Moved the team's heavy compute to NC State Hazel (data mirror, packed env, GPU holds, multi-GPU task queue).
- Calibrated synthetic renderer v5 and the realism measurement toolkit (per-cell / per-image statistics, fixed
  reference model).
- The full synthetic-data study: low dose, hard-case, failure-targeted, two-stage, annotation efficiency (1/2/3
  specimens), extra real tissue; plus LOSO failure analysis.
- Inference engineering on our checkpoints (Adit's pipeline ported; five new techniques tested and ruled out).
- The leaf experiment (callus + leaf, everything-in-one, 2-fold, 3 seeds).
- Comparison figures: same-mask renderer side-by-sides, model overlays on VAL and leaf (section 9).

## 9. Image index (paths relative to this `review/` folder; all PNG)

**Ready-made slides** (`figs/presentation/`, 16:9, rebuilt by `make_figures.py`):
| File | Use for |
|---|---|
| `01_task_data_split.png` | task, data, frozen split, metric |
| `02_baseline_vs_finetuned.png` | stock vs our fine-tuned models |
| `03_training_length_inference.png` | 100 / 200 / 300 epochs; inference modes |
| `04_renderer_side_by_side.png` | real vs old v4 vs new v5 on the same mask |
| `05_realism.png` | realism numbers (distance, stock-Cellpose AP) |
| `06_all_arms_paired_differences.png` | every synthetic / extra-tissue arm vs real-only, paired by seed |
| `07_annotation_efficiency.png` | 1 / 2 / 3 specimens with and without synthetic |
| `08_one_specimen_pairs.png` | per-specimen pairs |
| `09_failure_analysis.png` | where models fail |
| `10_summary.png` | six-line summary |
| `11_team_comparison_val12.png` | team table on VAL 1 + 2 |
| `12_contributions_conclusions.png` | contributions + conclusions |

**Model comparison on VAL callus 1 + 2** (`figs/showcase/models_callus_val12/`): stock, ours 100 ep (two-pass),
ours 100 ep + Adit's inference, ours 200 ep (two-pass), ours 200 ep + Adit's inference, Adit v3. Green = correct
cell (IoU >= 0.5), red = false positive, blue = missed ground-truth cell; titles give the whole-sample strict AP.
- `grid/callus_<n>_w<k>.png`: image + ground truth + all 6 models (4 windows per sample, picked from the ground truth
  by cell density, not by model results). Best single comparison slide.
- `pairs/<A>_vs_<B>/`: every pair of models (15 pairs) for the same windows, e.g. `stock_vs_ours200_adit`,
  `ours200_adit_vs_adit_v3`.
- `whole_sample/callus_<n>_<model>.png`: the whole 12k sample per model (overview).
- `check.json`: the pooled VAL 1 + 2 AP recomputed from these exact predictions (sanity check vs the tables).

**Leaf** (`figs/showcase/leaf_heldout/`): 4 held-out leaf_2 blocks, models that never saw leaf_2: stock, callus only,
callus + IM + SAM (two mixes), callus + leaf_1, everything + leaf_1; `grid/` and `pairs/` as above.
Also `figs/leaf/compare_callus_leaf_1_leaf_2_im_sam.png` (what the training crops of each organ look like).

**Synthetic renderers** (`figs/showcase/synthetic_renderers/`): all 18 TRAIN crops, each rendered on its own
hand-drawn mask by: real | old v4 | new v5 calibrated | v5 hard-case | v5 failure-targeted | v5 own-specimen.
- `grid/<k>_<crop>.png`: all six (full crop, 256 px training patch, patch + mask).
- `pairs/<A>_vs_<B>/`: every pair (15), e.g. `real_vs_v4_old`, `real_vs_v5`, `v4_old_vs_v5`.
Older equivalents: `figs/presentation/comparisons/1_real_vs_old_vs_new/` (18 crops), `2_all_renderer_variants/`,
`3_val_predictions/` (note: uses seed 0 of the 10% arm, its best seed: do not present as evidence that 10% helps).
Contact sheets: `figs/sheets/` (24 random / representative / hardest tiles per synthetic set).

**Samarth's figures** (copied from Hazel to `../../../samarth/` (= `PSI_Hackathon/samarth/`), mirroring `runs/psi_samarth/`): team overlays and
galleries for the final candidates (`v3/overlays/gallery/<candidate>/`, `v3/overlays/val/`), his figures
(`v3/figs/`, `measure/`, `samples/`). Folders named `test` / `gallery_test` show the team's sealed-TEST run (job 9),
which was not ours.

## 10. Numbers cheat sheet (VAL 1 + 2 strict unless noted)
| What | Number |
|---|---|
| Stock Cellpose-SAM | 0.150 (3x) / 0.186 (two-pass) |
| Ours real-only 100 ep | 0.440 ± 0.001 (all 4 VAL 0.475 ± 0.003) |
| Ours real-only 200 ep | 0.458 ± 0.005 |
| Ours + Adit's inference | 0.469 (100 ep) / 0.483 (200 ep) |
| Best synthetic arm | +0.002 ± 0.014 (noise) |
| Renderer realism | distance to real 3.89 -> 0.70; stock-Cellpose AP on fakes 0.68 -> 0.42 (real 0.17) |
| One more labelled specimen | +0.02-0.03 |
| Leaf: callus only -> callus + one leaf | 0.210 -> 0.444 |
| Adit v3 (team best) | 0.487 (recomputed by us from Samarth's saved VAL predictions with the same scorer; matches his card; the team table lists 0.493) |

## 11. Glossary
- **AP@0.5**: fraction TP / (TP + FP + FN) where a predicted cell counts as correct if it overlaps a ground-truth cell
  with IoU >= 0.5. AP@0.75 is the same at a stricter overlap (outline accuracy).
- **3x / 6x / 2x**: image shrunk by that factor before Cellpose runs (cells must be ~10-120 px for Cellpose).
- **Two-pass**: 3x run + 6x run, big cells taken from 6x. **Adit's inference**: 3x + 6x + 4x + 2x merge + TTA.
- **TTA**: test-time augmentation (flipped copies averaged). **CLAHE**: local contrast equalisation.
- **Paired seeds**: arms trained with the same seed draw the same training patches, so their difference isolates the
  arm's effect. **LOSO**: leave-one-specimen-out.
- **v4 / v5**: our old (hand-designed) and new (measurement-calibrated) synthetic renderers.
