# PSI Hackathon: approaches and experiment log

Living log of what we tried, why, what happened, and the numbers. Newest status first, then the
story in order. All scores are on **VAL** unless a row says otherwise; **TEST has never been touched**
(`logs/test_access.log` does not exist).

Last updated: 2026-10-24 12:35 EDT.

## 1. Status at a glance

| Item | State |
|---|---|
| Best single-scale model (VAL AP@0.5) | Real + mesh naive 0.480, real-only 0.472-0.474 (all within noise); stock 0.237 |
| Synthetic data | Adding 50% synthetic to real training is within run-to-run noise for both the train-mask pilot and the mesh slices (AP@0.5 0.468-0.480 vs real-only 0.472-0.474). Synthetic ALONE beats stock (0.291 vs 0.174) |
| Best so far (VAL AP@0.5) | Real + mesh plant-aware synthetic, ds2 + ds3 merged: **0.485** (real-only merged 0.481-0.483, within CI); stock 0.237 |
| Run-to-run noise | Two identical real-only runs: 0.474 vs 0.472 pooled, per-sample diff +0.003 [-0.008, +0.018] |
| Running now | Nothing. No GPU held |
| Next decision | Where synthetic should matter: fewer real images (scaling curve) or synthetic pretraining then real fine-tune |
| GPU | H100 hold (job 1526979, gpu17) ran 01:11-07:11 EDT 2026-10-24 and ended at its 6 h limit; resubmit `jobs/gpu_hold.sbatch` or use 2 h L40S jobs for the next runs |

### What we've learned so far
1. Fine-tuning Cellpose-SAM on 18 real crops (3 samples) doubles stock Cellpose: 0.237 → 0.47 AP@0.5.
2. Small cells are the main gap (recall 0.29), not giant cells (0.82). Running the same model at 2x
   as well as 3x and merging lifts small-cell recall to 0.36 with no extra training.
3. Synthetic images carry real signal: trained on fakes alone, the model beats stock (0.291 vs 0.174).
4. Adding 50% synthetic to the 18 real crops stays within run-to-run noise (±0.01), whether the fakes
   reuse train masks or come from new mesh-slice shapes.
5. The plant-aware renderer gives better outlines than the naive one (AP@0.75 +0.015, 4/4 samples).
6. A third, ~13x inference pass adds nothing; full resolution (ds1) doesn't help a 3x-trained model.

## 2. Goal and approach

**Goal:** show that synthetic DAPI/PolyT images rendered from cell masks improve Cellpose-SAM
segmentation of real plant tissue, judged on real-image metrics.

**Plan (team playbook, sections 6-9), with where each step stands:**
| Step | State |
|---|---|
| 1. Masks: real train masks first, then 3D-mesh slices | Both done (18 train crops; 318 mesh slices from im, sam, root) |
| 2. Renderer: plant biology + optics, randomized per image | Done (`render.py`), plus a naive version for the ablation |
| 3. Fine-tune on real + synthetic vs real-only, same step budget | Done twice (pilot, mesh): within noise |
| 4. Multi-scale inference | Done: ds2 + ds3 merge helps small cells; 3-pass doesn't help |
| 5. Leak-proof evaluation (`compare.py`) | Used for every comparison; TEST untouched |
| 6. Synthetic where real data is scarce (scaling curve, pretraining) | Next |

## 3. Compute and setup

| When | What | Why | Result |
|---|---|---|---|
| 2026-10-23 | Moved work from the hack04 VM to NC State Hazel | The VM is shared by 4 people with 15 GB RAM | Data, env and jobs run in `/gpfs_common/share01/nwiai/psi_hackathon` |
| 2026-10-23 | Copied `hackathon-data` (451 files, 120.9 GB) with 8 parallel rsync streams in tmux | Slow lazy-loaded VM disk (~4 MB/s per stream) | MD5 of every file matches on both sides (`data/.sync/VERIFIED`) |
| 2026-10-23 | Packed the Python env into a tar unpacked to node-local disk per job | Imports from GPFS took ~70 s | Imports in 2.6 s |
| 2026-10-24 | GPU choice | L40S / RTX 6000 Pro are capped at 2 h for our account (`short_gpu`); 6 h needs the `gpu` partition | Held an H100 for 6 h; quick jobs can use L40S (start in < 1 min) |

Teammate setup: `TEAM_SETUP_GUIDE.md` in the project folder.

## 4. Data and split

### Inventory (`inventory.py`, 41 samples)
| Organ | Labelled | Stains | Median cell diameter | Note |
|---|---|---|---|---|
| callus | 11 | DAPI + PolyT | 111-173 px (95th pct 360-590) | 43-76% of cells > 120 px: far beyond Cellpose-SAM's 7.5-120 px range |
| im | 13 | cellwall + DAPI | 47-80 px | |
| nodule | 3 | DAPI-cellwall | 20-26 px | masks cover 5-9% |
| sam | 2 (+5 unlabelled) | cellwall | ~89 px | |
| root | 5 | cellwall z-stacks | - | 3D, not usable by the 2D crop tool |
| leaf | 2 | DAPI + PolyT | not measured on purpose | test organ; masks inflate to 16-19 GB in RAM |

### Which masks are hand-drawn?
No `_seg.npy` / `ismanual` files exist anywhere in the data. Evidence instead: Cellpose numbers its
cells top-to-bottom; hand-drawn masks number them in drawing order (`mask_provenance.py`).

| Organ | Label-order score (1.0 = Cellpose-like, ~0.5 = drawing order) | Reading |
|---|---|---|
| callus (all 11) | 0.42-0.55 | consistent with hand-drawn; callus_9 confirmed hand-drawn |
| sam | 0.47, 0.60 | likely manual |
| im | 0.97-1.00 | automatic tool |
| nodule | 1.00 | automatic tool |

All val/test masks are callus, so all are used as ground truth.

### Split v1 (frozen 2026-10-24 00:10, kept, never scored)
train callus 9, 4, 2, 5, 3 · val 10, 7, 1, 6 · test 11, 8 + leaf. Lives in `code/ncpsi_eval`.

### Split v2 (in use, `code/ncpsi_v2`, `SPLIT_V2.md`)
| | Samples | Why |
|---|---|---|
| train | callus 9, 3, 4 (+ im, nodule, sam, root) | same as the team's dev set (`harsha` branch), so results line up |
| val | callus 1, 2, 6, 10 | team val (1, 2) + team spares; 4 samples so `compare.py`'s CI means something |
| test | callus 5, 7, 8, 11 + leaf | team's random draw (seed 2026), untouched; leaf = an organ never trained on |

Why v2: the team already had a random 4-sample test set and results on it; v1 conflicted with it.
No scores existed on v1, so switching was not a re-split after seeing results. callus_9 stays in
train: it is the tutorial image the starter notebook already trained on.

## 5. Evaluation protocol and leak guards
- AP = TP / (TP + FP + FN) at IoU 0.5 (Cellpose convention), pooled over crops; also AP@0.75,
  per-sample mean, recall by size: small < 5k px², medium 5k-100k, large > 100k (native resolution).
- `compare.py` = the judge: per-sample paired difference, bootstrap 95% CI over samples.
- `guard.py` enforces: frozen split (`split.lock`), no val/test sample in training, no near-copies of
  held-out crops, synthetic data must list every real sample it read (`synth_manifest.json`), and
  TEST only with `--final` (logged).

## 6. Experiment log

| When (EDT) | Experiment | Why | What happened |
|---|---|---|---|
| 10-24 00:10 | v1 crops + 2-epoch smoke test (L40S) | Kit scripts had never run against real Cellpose | Found 2 bugs (section 9); smoke passed in 2.5 min |
| 10-24 00:40 | Mask provenance check | Kit rule: evaluate only on hand-drawn masks | First version wrong (NumPy bug); fixed version agrees with team's QC |
| 10-24 01:26 | v2 crops at 3x and 2x downsample | Callus cells too big for Cellpose-SAM | 18 train / 18 val / 22 test crops per scale |
| 10-24 01:28 | Baseline sweep: cpsam, cpsam_v2 × DAPI / PolyT / both × 3x / 2x, + two-pass | Stock number to beat | Best stock 0.237 (cpsam_v2, both, 3x, two-pass) |
| 10-24 01:37 | Real-only fine-tune, 100 epochs × 100 patches, both channels and PolyT | The bar synthetic must beat | 0.462 / 0.472; beats stock on all 4 val samples, CI excludes 0 |
| 10-24 01:48 | Renderer v1 → v2 → v3 previews | Check realism on train crops before generating | See section 8 |
| 10-24 02:20 | 3-pass inference check (~13x total shrink) | Large-cell recall 0.77: is a giant-cell scale needed? | No: 3-pass recall ≤ 2-pass, AP drops. Render ds3 only |
| 10-24 02:25 | Pilot: 150 plant-aware + 150 naive images; 3 fine-tunes, same 10,000 steps | Does synthetic help at all? Does the biology matter? | No overall change (AP@0.5 0.468-0.474); plant-aware helps small cells slightly. Three runs sharing the H100 took 59 min |
| 10-24 03:37 | Multi-scale merge: real-only model on ds2 and ds1 crops (small cells) merged onto its ds3 prediction (large), k/cover swept | Small-cell recall (0.29) is the real gap, not giant cells (0.82) | ds2 + ds3: AP@0.5 0.474 → 0.483, small recall 0.29 → 0.36; ds1 doesn't help |
| 10-24 03:37 | Synthetic-only fine-tune (150 plant-aware images, 10,000 steps) | Do the fakes carry signal on their own? | Yes: 0.291 vs stock 0.174 (4/4 samples), but below real-only 0.451 |
| 10-24 03:47 | Mesh slices (20 im tips, 2 sam, root; callus held back, leaf never) at the ds3 scale, sized to real small cells; 300 plant-aware + 300 naive; 3-way comparison at 10,000 steps | Pilot fakes reused the 18 train masks: no new cell shapes | 318 slices (21.5-37 px target cell size vs real median 37 px). No significant change: plant-aware 0.478, naive 0.480, real-only 0.472 |

## 7. Results (VAL, split v2, 18 crops from 4 samples)

### How the baseline was made
**Baseline = stock Cellpose-SAM, no fine-tuning, with the best inference setting we could find on VAL.**
It answers: how well does the off-the-shelf model do if we only tune how we run it?

1. **Val images:** `make_crops.py` cut 3072 × 3072 px windows (native resolution) on a fixed grid from
   val samples callus 1, 2, 6, 10, keeping windows where labelled cells cover ≥ 30% of the area:
   18 crops. Each crop was shrunk 3× (1024² px, "ds3") and 2× (1536² px, "ds2"), with DAPI and PolyT as
   two channels. The same 18 crops hold 686 small, 3,171 medium and 159 large ground-truth cells.
2. **Predictions:** `run_cellpose.py` ran the pretrained model on every crop for each setting:
   - model: `cpsam` (original Cellpose-SAM) or `cpsam_v2` (Cellpose 4.2.1.1's default)
   - input: DAPI only (`--channels 0`), PolyT only (`1`), or both (`0,1`)
   - scale: ds3 or ds2 crops; `--diameter 0` (no extra rescale)
   - two-pass (ds3 only): a second pass at half resolution (`--two-pass 60`, i.e. the team's "6x"),
     merged with `merge.py`, with `--max-size-fraction 0.9` so big masks aren't deleted
3. **Scoring:** `evaluate.py` matched each prediction to the hand-drawn masks one-to-one (Hungarian
   matching at IoU ≥ 0.5). AP = TP / (TP + FP + FN), pooled over all crops. Cells cut by the crop
   edge are not scored. Predictions outside the labelled area (masks dilated 25 px) are ignored, so
   unlabelled tissue is not counted as false positives. Size bins use native-resolution areas.
4. **Choosing:** the baseline is the setting with the highest AP@0.5 on VAL. TEST was not used.

All 16 baseline settings (sorted by AP@0.5 within each scale):
| Scale | Model | Input | Passes | AP@0.5 | AP@0.75 | Recall small / medium / large | Merges / splits |
|---|---|---|---|---|---|---|---|
| ds3 | **cpsam_v2** | **both** | **2** | **0.237** | 0.080 | 0.14 / 0.32 / 0.49 | 161 / 213 |
| ds3 | cpsam_v2 | both | 1 | 0.215 | 0.074 | 0.17 / 0.29 / 0.26 | 115 / 209 |
| ds3 | cpsam_v2 | PolyT | 2 | 0.206 | 0.067 | 0.10 / 0.26 / 0.64 | 132 / 123 |
| ds3 | cpsam_v2 | PolyT | 1 | 0.194 | 0.068 | 0.11 / 0.25 / 0.43 | 91 / 124 |
| ds3 | cpsam | PolyT | 2 | 0.188 | 0.075 | 0.05 / 0.23 / 0.65 | 101 / 80 |
| ds3 | cpsam | PolyT | 1 | 0.171 | 0.063 | 0.06 / 0.22 / 0.40 | 74 / 79 |
| ds3 | cpsam | both | 2 | 0.117 | 0.040 | 0.06 / 0.15 / 0.27 | 40 / 100 |
| ds3 | cpsam | both | 1 | 0.110 | 0.032 | 0.06 / 0.14 / 0.15 | 26 / 75 |
| ds3 | cpsam_v2 | DAPI | 1 | 0.089 | 0.047 | 0.01 / 0.10 / 0.55 | 65 / 61 |
| ds3 | cpsam | DAPI | 1 | 0.079 | 0.042 | 0.02 / 0.09 / 0.54 | 61 / 60 |
| ds2 | cpsam_v2 | PolyT | 1 | 0.196 | 0.060 | 0.13 / 0.27 / 0.21 | 68 / 177 |
| ds2 | cpsam_v2 | both | 1 | 0.195 | 0.061 | 0.19 / 0.29 / 0.08 | 88 / 260 |
| ds2 | cpsam | PolyT | 1 | 0.176 | 0.060 | 0.09 / 0.25 / 0.16 | 71 / 131 |
| ds2 | cpsam | both | 1 | 0.099 | 0.024 | 0.10 / 0.14 / 0.01 | 17 / 122 |
| ds2 | cpsam_v2 | DAPI | 1 | 0.078 | 0.035 | 0.01 / 0.10 / 0.26 | 45 / 60 |
| ds2 | cpsam | DAPI | 1 | 0.070 | 0.032 | 0.02 / 0.09 / 0.18 | 37 / 67 |

Per-sample AP@0.5 of the baseline: callus_1 0.165, callus_2 0.163, callus_6 0.243, callus_10 0.234.
For comparison, the team's stock numbers on their val (callus 1 + 2 only, their code) were 0.150-0.179,
consistent with ours on those two samples (0.163-0.165).

### Baseline vs real-only fine-tune (ds3 = 3x downsample)
| Run | AP@0.5 | AP@0.75 | Recall small / medium / large |
|---|---|---|---|
| **Real-only fine-tune, PolyT** | **0.472** | 0.223 | 0.32 / 0.62 / 0.78 |
| Real-only fine-tune, both channels | 0.462 | 0.220 | 0.29 / 0.61 / 0.77 |
| Stock cpsam_v2, both, two-pass | 0.237 | 0.080 | 0.14 / 0.32 / 0.49 |
| Stock cpsam_v2, both, single pass | 0.215 | 0.074 | 0.17 / 0.29 / 0.26 |
| Stock cpsam_v2, PolyT, two-pass | 0.206 | 0.067 | 0.10 / 0.26 / 0.64 |
| Stock cpsam, PolyT, two-pass | 0.188 | 0.075 | 0.05 / 0.23 / 0.65 |
| Stock cpsam_v2, DAPI only | 0.089 | 0.047 | 0.01 / 0.10 / 0.55 |

Per-sample AP@0.5, real-only both vs best stock: callus_1 0.352 vs 0.165, callus_2 0.411 vs 0.163,
callus_6 0.512 vs 0.243, callus_10 0.494 vs 0.234.

Takeaways: fine-tuning on 18 real crops doubles stock Cellpose. cpsam_v2 > cpsam. 3x > 2x.
PolyT ≈ both channels after fine-tuning. Stock DAPI alone is poor.

### Multi-pass inference on the fine-tuned models
| Model | Passes | AP@0.5 | Large recall | Merges |
|---|---|---|---|---|
| Real-only, both | 1 | 0.462 | 0.77 | 313 |
| | 2 | 0.436 | 0.88 | 459 |
| | 3 | 0.402 | 0.87 | 489 |
| Real-only, PolyT | 1 | 0.472 | 0.78 | 317 |
| | 2 | 0.450 | 0.86 | 469 |
| | 3 | 0.419 | 0.85 | 488 |

A second pass finds more giant cells but adds merges; a third adds nothing. Tuning the merge rule
(`merge.py` k / cover) on VAL is an open item.

### Synthetic pilot (2026-10-24, finished 03:27)
Same budget for all three: 100 epochs × 100 patches, batch 1, both channels, ds3, equal weight per
real sample; synthetic runs draw 50% of patches from 150 rendered images (same 18 train masks).

| Run | AP@0.5 | AP@0.75 | Per-sample mean | Recall small / medium / large |
|---|---|---|---|---|
| Real only | 0.474 | 0.221 | 0.451 | 0.29 / 0.62 / 0.82 |
| Real + naive synthetic (50%) | 0.474 | 0.220 | 0.451 | 0.27 / 0.61 / 0.77 |
| Real + plant-aware synthetic (50%) | 0.468 | 0.220 | 0.450 | 0.28 / 0.61 / 0.78 |

`compare.py` (per-sample, 95% CI):
| Comparison | AP@0.5 diff | Notable size bins |
|---|---|---|
| plant-aware vs real only | -0.001 [-0.019, +0.012], 2 wins / 2 losses | small +0.010 [+0.002, +0.019]; large recall -0.031 [-0.073, +0.011] |
| naive vs real only | +0.000 [-0.016, +0.012] | large recall -0.040 [-0.078, +0.007] |
| plant-aware vs naive | -0.001 [-0.004, +0.002] | small +0.007 (better), medium -0.010 (worse) |

Reading: at this scale synthetic data neither helps nor clearly hurts. The plant-aware renderer gives
a small but consistent gain on small cells and a small loss on medium ones; giant-cell recall dips
slightly with either synthetic set (not significant). Likely reason: the synthetic images reuse the
same 18 train masks, so they add new appearances but no new cell shapes or sizes. The equal-per-sample
real-only run (0.474) matches the earlier uniform-sampling run (0.462) within noise.

### Synthetic only (2026-10-24, finished 04:18)
Trained on the 150 plant-aware pilot images alone (no real images), same 10,000 steps.

| Run | AP@0.5 (per-sample mean) | Large-cell recall | vs stock (CI) | vs real-only (CI) |
|---|---|---|---|---|
| Synthetic only | 0.291 | 0.74 | +0.117 [+0.087, +0.147], 4/0 wins | -0.160 [-0.189, -0.126], 0/4 |
| Stock cpsam_v2, both, single pass | 0.174 | 0.22 | | |
| Real only (pilot) | 0.451 | 0.80 | | |

Reading: the fakes carry real signal. With no real image at all, the model beats stock Cellpose on
every val sample, mostly on medium and large cells (large-cell recall 0.22 → 0.74). It is still well
below real-only training, and does nothing for small cells (AP small 0.04 → 0.05).

### Multi-scale merge for small cells (2026-10-24, finished 03:49)
Real-only model (`pilot_real_only`, trained at ds3) run on finer crops of the same tissue, its
prediction resized onto the ds3 grid and merged with the ds3 prediction (`multiscale.py` +
`merge.py`), swept over k ∈ {2, 3, 5} and cover ∈ {0.4, 0.6, 0.8} on VAL, scored on ds3 ground truth.

| Run | AP@0.5 | AP@0.75 | Recall small / medium / large | Merges / splits |
|---|---|---|---|---|
| **ds2 + ds3 merged (k 2, cover 0.8)** | **0.483** | 0.211 | **0.36** / 0.67 / 0.84 | 316 / 351 |
| ds2 + ds3 merged (any other k, cover) | 0.482-0.483 | 0.211-0.212 | 0.36 / 0.67 / 0.83-0.84 | 315-332 / 330-355 |
| ds3 only (reference) | 0.474 | 0.221 | 0.29 / 0.62 / 0.82 | 309 / 239 |
| ds2 only (scored on ds2 ground truth) | 0.473 | 0.218 | 0.35 / 0.65 / 0.59 | 272 / 308 |
| ds1 + ds3 merged (best) | 0.462 | 0.206 | 0.36-0.37 / 0.66 / 0.82 | 305-323 / 358-392 |
| ds1 only (scored on ds1 ground truth) | 0.370 | 0.165 | 0.32 / 0.57 / 0.03 | 193 / 337 |

`compare.py`, ds3 only vs ds2 + ds3 merged: AP@0.5 +0.011 [-0.001, +0.023], 3/1 wins;
small +0.017 [+0.004, +0.031] and medium +0.016 [+0.001, +0.026] (both better, CI excludes 0);
large-cell recall +0.017 [0.000, +0.035]; AP@0.75 -0.008 [-0.013, -0.003] (slightly worse outlines).

Reading: running the same model at 2x as well lifts small-cell recall from 0.29 to 0.36 and medium
from 0.62 to 0.67 with no extra training, and the merge setting barely matters. Going to full
resolution (ds1) does not help: the model was trained at ds3. Outlines get slightly worse (AP@0.75).

### Mesh-slice synthetic, 3-way (2026-10-24, finished 05:01)
`mesh_slice.py` cut 318 virtual sections (228 from 20 im meristem tips, 60 from sam 1-2, 30 from root;
callus.ply held back because its specimen is unknown, leaf never). Pixel size per slice was set so
the median cell diameter equals a target drawn from the 10th-50th percentile of whole real TRAIN
cells at ds3 (21.5-37 px; real median 37 px). Canvases fitted to the tissue (256-1024 px a side).
300 plant-aware and 300 naive images were rendered from the same slices with the same seed.
Same budget as the pilot: 10,000 steps, both channels, ds3, 50% synthetic.

| Run | AP@0.5 | AP@0.75 | Per-sample mean | Recall small / medium / large |
|---|---|---|---|---|
| Real + mesh naive (50%) | 0.480 | 0.221 | 0.458 | 0.30 / 0.63 / 0.79 |
| Real + mesh plant-aware (50%) | 0.478 | 0.222 | 0.456 | 0.29 / 0.62 / 0.79 |
| Real only (repeat run) | 0.472 | 0.224 | 0.454 | 0.29 / 0.62 / 0.80 |
| Real only (pilot run) | 0.474 | 0.221 | 0.451 | 0.29 / 0.62 / 0.82 |

| Comparison | AP@0.5 diff [95% CI] | Notable |
|---|---|---|
| real only, run 1 vs run 2 (noise) | +0.003 [-0.008, +0.018] | everything within ±0.01 |
| mesh plant-aware vs real only | +0.002 [-0.014, +0.014], 3/1 wins | small AP +0.009 [-0.012, +0.026] |
| mesh naive vs real only | +0.003 [-0.004, +0.011] | AP@0.75 -0.009 [-0.012, -0.005] (worse outlines) |
| mesh plant-aware vs naive | -0.001 [-0.011, +0.012] | AP@0.75 +0.007 [0.000, +0.012] (better outlines); small +0.009 [-0.002, +0.018] |

Reading: new cell shapes did not change the picture. With 18 real crops in training, 50% synthetic
moves AP@0.5 by less than the run-to-run noise (±0.01). The plant-aware renderer gives slightly
better outlines than the naive one (AP@0.75), the only consistent biology effect so far. Since
synthetic data alone clearly beats stock (above), the likely reading is that 18 real crops already
saturate what this budget can learn; synthetic data should matter most when real data is scarcer.

### Mesh models with ds2 + ds3 merged inference (2026-10-24, 05:10)
Same merge as above (k 2, cover 0.8, chosen on VAL earlier) applied to the three mesh-run models.

| Run (ds2 + ds3 merged) | AP@0.5 | AP@0.75 | Per-sample mean | Recall small / medium / large |
|---|---|---|---|---|
| **Real + mesh plant-aware** | **0.485** | 0.215 | **0.469** | 0.37 / 0.66 / 0.82 |
| Real only (pilot run) | 0.483 | 0.211 | 0.462 | 0.36 / 0.67 / 0.84 |
| Real only (repeat run) | 0.481 | 0.215 | 0.463 | 0.35 / 0.67 / 0.82 |
| Real + mesh naive | 0.478 | 0.207 | 0.464 | 0.39 / 0.67 / 0.82 |

| Comparison (merged) | AP@0.5 diff [95% CI] | Notable |
|---|---|---|
| plant-aware vs real only | +0.006 [-0.006, +0.020], 3/1 wins | small +0.017 [-0.002, +0.035] (close to significant) |
| naive vs real only | +0.002 [-0.005, +0.009] | medium +0.011 and large +0.026 better (4/0); AP@0.75 -0.010 worse (0/4) |
| plant-aware vs naive | +0.004 [-0.013, +0.018] | AP@0.75 +0.015 [+0.008, +0.020], 4/0 (better outlines) |

Reading: multi-scale inference and synthetic data stack a little: real + mesh plant-aware with
merged inference is the best VAL number so far (0.485 pooled, 0.469 per-sample mean), but its gain
over real-only is still inside the CI. The plant-aware vs naive outline advantage (AP@0.75) is now
seen in both the ds3 and the merged runs, on all 4 samples.

## 8. Synthetic renderer (`render.py`)

Mask → (DAPI, PolyT) uint16, make_crops format, `synth_manifest.json` listing every real sample read.
Per-cell work touches only that cell's bounding box; ~1.5-2 s per 1024² image on CPU.

| Layer | What it draws | Randomized |
|---|---|---|
| Cells (both channels) | small cells filled, big cells rim-only with dark interior; soft switch at a diameter cutoff | cutoff, rim width, fill level, texture |
| DAPI | blurred cell walls + weaker cell structure, sparse nuclei (centred in small cells, at the wall in big ones, missing 30-70%) | wall width, gaps, brightness |
| Both | bright clumps along walls, a few saturating hotspots, faint haze in unlabelled areas | density, amplitude |
| Optics | per-tile vignetting, stitching seams with dark corner marks, uneven light, gamma, blur, Poisson + read noise, camera offset | all |
| Calibration | camera offset and dynamic range from TRAIN crops only | |

Iterations (previews in `figs/`, each fake rendered on the same mask as a real train crop):
| Version | Change | Why |
|---|---|---|
| v1 | first build | walls too thin and clean, small cells not filled in DAPI, PolyT too grainy |
| v2 | thick blurry walls, shared structure across channels, clumps, hotspots | real channels look alike; real small cells filled in both |
| v3 | wall brightness solved per image to a random target 0.05-0.7 (achieved ~0.15-0.64; real 0.08-0.46); background haze | cover every real train sample instead of matching one |
| naive | no DAPI walls, all cells filled, centred nuclei, same optics | ablation: does plant biology matter? |
| v3.1 | wall gain may go negative (dark wall line between two bright rims) | low wall targets were unreachable: big-cell rims touch the wall |
| v4 | fill-vs-rim cutoff set from the real TRAIN median cell size (37 px at ds3), not each mask's own median | an all-small meristem slice would have been drawn half rim-only |

### Mesh slicer (`mesh_slice.py`)
Same method as the starter notebook's `section_mesh()` (plane × labelled triangles → per-cell
segments → shapely polygons → raster), vectorised over triangles; ~1-3 s per slice.

| Choice | Value | Why |
|---|---|---|
| Meshes | 20 im meristem tips, sam 1-2, root | small dense cells first (the gap); all train organs |
| Not used | callus.ply (held back), leaf meshes (never) | callus specimen unknown, could be a val/test sample; leaf is the test organ |
| Plane | random direction, through the middle 70% of the tissue | varied cuts |
| Scale | pixel size per slice so the median cell diameter = a target from the 10th-50th percentile of whole real TRAIN cells at ds3 (21.5-37 px) | fakes must teach real cell sizes at the training scale |
| Canvas | fitted to the section, 256-1024 px a side | Cellpose's 256 px training patches should land on tissue |
| Kept | slices with ≥ 30 cells; largest polygon per cell | no tiny or fragmented masks |

Previews: `figs/mesh_plant_preview.png`, `figs/mesh_naive_preview.png`.

## 9. Bugs found and fixes
| Bug | Effect | Fix |
|---|---|---|
| Leaf masks: 30 MB on disk, 16-19 GB decoded | Crop scan would load each whole mask | Strip reader in `data_io.py` decodes one row band once (~40 s per leaf) |
| Kit asked for `cpsam`, env only had `cpsam_v2`; compute nodes have no internet | First smoke test hung 8 min, then failed | Downloaded `cpsam` on the login node; both cached |
| `train.py` never created `--save-dir` | Model save crashed | `mkdir(parents=True)` |
| `np.unique(return_index=True)` gave wrong indices on uint16/uint32 masks | Provenance check said 9 callus masks were Cellpose output | Strip-by-strip int64 method, verified row by row |
| Cellpose ignores `train_probs` when `nimg_per_epoch` = number of images | Mixing ratios would silently do nothing | `train.py` refuses that combination |
| Renderer calibration read zero padding as camera offset | Fakes saturated black/white | Ignore exact zeros |
| Results summary de-duplicated by run name across scales | ds3 single-pass baselines hidden | Group by crop set |
| Wall-level solver could not go below ~0.43 | Low wall targets silently missed | Allow a negative wall gain (renderer v3.1) |
| Fill-vs-rim cutoff relative to each mask's own median | Meristem slices half drawn as rim-only giant cells | Absolute cutoff from real TRAIN cell size (renderer v4) |
| Slice size targets included cells cut by crop edges | Targets as low as 1.1 px, tiny fake cells | Whole cells only, 10th-50th percentile |
| Slices placed on a fixed 1024² canvas | Images mostly background | Canvas fitted to the section |
| tmux sessions live on one login node; `ssh hazel` may land on another | One launch failed silently | Check `hostname` before attaching; sessions listed in section 11 |
| Training logs are buffered | No epoch progress visible while training | Check GPU use with `srun --overlap nvidia-smi`; logs fill at the end |

## 10. Open questions and next steps
- [x] Pilot result: no overall change; plant-aware helps small cells slightly (section 7).
- [ ] Scaling curve: 1, 2, 3 real samples with and without synthetic (playbook arm 7).
- [ ] Synthetic pretrain, then real fine-tune (playbook arm 4).
- [ ] Mixing ratios 1:1, 3:1, 10:1 on VAL.
- [x] Mesh-slice masks from im, sam, root (callus.ply held back: specimen unknown; leaf never).
- [x] Multi-scale merge for small cells: ds2 + ds3 helps; k/cover barely matter (k 2, cover 0.8 chosen on VAL).
- [ ] Train a model at ds2 (not just run the ds3 model on ds2 crops) for the small-cell pass.
- [ ] Ask organizers: which leaf masks are hand-drawn; is there a separate official evaluation set;
      which specimen `callus.ply` comes from (can its slices be used?).
- [ ] Final TEST run once, with `--final`, after all choices are frozen on VAL.

## 11. Where everything lives (Hazel)
| What | Path (under `/gpfs_common/share01/nwiai/psi_hackathon/`) |
|---|---|
| Data (read-only, verified) | `data/hackathon-data/` |
| Kit, split v2, `results.csv` (every scored run) | `code/ncpsi_v2/` |
| Crops (ds3, ds2, ds1) | `code/ncpsi_v2/crops_callus_ds{3,2,1}/{train,val,test}` |
| Predictions, one folder per run | `code/ncpsi_v2/preds/crops_callus_ds*/<run>/` (`config.json`, `metrics_per_crop.csv`, `summary.json`) |
| Models + training logs | `code/ncpsi_v2/models/` (`models/<name>`, `<name>_trainlog.json`) |
| Mesh slices | `code/ncpsi_v2/slices/mesh_ds3/` (`slices_manifest.json`) |
| Synthetic sets | `code/ncpsi_v2/synth/{pilot,mesh}_{plant,naive}_ds3/` (each with `synth_manifest.json`, `render_params.json`) |
| Preview figures | `code/ncpsi_v2/figs/` |
| Split v1 (frozen record) | `code/ncpsi_eval/` |
| Logs | `runs/ncpsi_v2/` (`pipeline.log`, `pilot.log`, `multiscale.log`, `mesh.log`, `ms_mesh.log`, `train_*.log`) |
| GPU hold | `runs/hold/CURRENT` (job id); run inside it: `srun --jobid=<id> --overlap bash jobs/in_hold.sh python ...` |
| tmux | `psi-v2` on login02; `psi-ms`, `psi-mesh` on login01 (`ssh login0N`, then `tmux attach -t <name>`) |

### Scripts (all in `code/ncpsi_v2/`)
| Script | What it does |
|---|---|
| `pipeline_v2.sh` | freeze split v2 → crops → baseline sweep → real-only training → evaluate → compare |
| `pilot.sh` | 3-pass check; render pilot sets; 3-way fine-tune comparison |
| `multiscale.sh` | real-only model on ds2/ds1 crops, merge sweep onto ds3; synthetic-only run |
| `mesh.sh` | slice meshes, render plant/naive, 3-way comparison |
| `ms_mesh.sh` | ds2 + ds3 merged inference for the mesh-run models |
| `render.py`, `mesh_slice.py`, `multiscale.py`, `plot_synth.py`, `mask_provenance.py` | new tools (README) |
