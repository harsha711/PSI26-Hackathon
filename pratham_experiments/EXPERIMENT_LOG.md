# PSI Hackathon: approaches and experiment log

Living log of what we tried, why, what happened, and the numbers. Newest status first, then the
story in order. All scores are on **VAL** unless a row says otherwise; **TEST callus (5, 7, 8, 11) has never been
touched by us**. The leaf test organ was used only in the user-approved leaf experiment (2026-10-25 03:30); every
leaf scoring run is logged in `logs/test_access.log`.

Last updated: 2026-10-25 05:45 EDT. Next session: read `HANDOFF.md` first; slides: `review/PRESENTATION_BRIEF.md`.
(Section 1 below is the 22:50 status; later results: section 7 "Sprint" bottom entries and `review/RESULTS_ALL.md`.)

## 1. Status at a glance

| Item | State |
|---|---|
| Metric | **Team evalkit** (strict, whole samples, native resolution) via `team_eval.py`, two-pass (3x + 6x), all 4 VAL samples (callus 1, 2, 6, 10); our lenient `evaluate.py` as a diagnostic second kit. Older rows below use the lenient kit |
| **Final model** | 18 x 1024 px crops (callus 9/3/4), init cpsam, real-only 100 ep, team two-pass: **0.475 ± 0.003** (3 seeds; AP@0.75 0.230; VAL 1 + 2 0.440; lenient 0.470). Unchanged after the sprint: no synthetic recipe beats it when replicated |
| Model selection rule | All 4 VAL samples, seed-averaged (user, 15:40); VAL 1 + 2 always reported too |
| **Sprint verdict** (section 7 "Sprint", 22:40) | 10% calibrated synthetic: +0.010 / -0.006 / -0.009 over 3 paired seeds (mean -0.002 ± 0.010), not repeatable. 25%: -0.004 (0/3 up). Hard-case 25% -0.009, failure-targeted 25% -0.015 (1 of 3 seeds) |
| **Annotation efficiency** | 1 labelled specimen 0.437 -> 0.439 with synthetic; 2 specimens 0.466 -> 0.467; 3 specimens 0.475 -> 0.471. Synthetic does not replace a labelled specimen. Only replicated gain: callus 3 alone (4 crops) 0.402 -> 0.418, +0.016 ± 0.007, 3/3 seeds; callus 4 alone -0.009 (0/3) |
| Realism | New calibrated renderer v5 (`render_cal.py`): stock cpsam_v2 0.422 on its fakes (old v4 0.681, real 0.171); distance to real per image 0.70 (v4 3.89). Closer, still ~2.5x easier than real |
| Earlier synthetic results | Two-stage (mesh 100 -> real 100) ties real-only (0.475); 50% mix at 200 ep 0.473; synthetic alone beats stock (0.25 vs 0.17) |
| Epochs (real-only, 18 crops) | 100 -> 200 -> 300 ep: 0.475 -> 0.469 -> 0.464 (overfits); 500 ep runs cancelled (user, 19:45) |
| Run-to-run noise | Seed sd 0.002-0.008 for these recipes; single-seed differences of 0.01 are common (10% arm) |
| Running now (22:50) | Last 2 failure-targeted seeds (`sp_tgt25_c934_s0/1`) in H100 hold 1536616 (ends 00:20). Second H100 hold 1539999 queued, Slurm estimate Tue 27 Oct (not useful before judging) |
| GPU access | Account `nwiai_gpu`: QOS `gpu` (4 days, `gpu` partition; pool of 12 GPUs shared by all users, full) and `short_gpu` (2 h on idle `gpu_partners` GPUs). No partner QOS. Longer runs on partner GPUs need the `scavenger_gpu` pilot (on request via hpc.ncsu.edu Contact Us) |
| Ensemble | Best real-only and best two-stage make mostly the same errors; keep one model |
| Blocked | cpdino: the `dinov3` package is not installed (section 9) |

### What we've learned so far
1. Fine-tuning Cellpose-SAM on 18 real crops (3 samples) doubles stock Cellpose: 0.237 → 0.47 AP@0.5.
2. Small cells are the main gap (recall 0.29), not giant cells (0.82). Running the same model at 2x
   as well as 3x and merging lifts small-cell recall to 0.36 with no extra training.
3. Synthetic images carry real signal: trained on fakes alone, the model beats stock (0.291 vs 0.174).
4. Adding 50% synthetic to the 18 real crops stays within run-to-run noise (±0.01), whether the fakes
   reuse train masks or come from new mesh-slice shapes.
5. The plant-aware renderer gives better outlines than the naive one (AP@0.75 +0.015, 4/4 samples).
6. A third, ~13x inference pass adds nothing; full resolution (ds1) doesn't help a 3x-trained model.
7. (Sprint) Measured-statistics rendering makes synthetic images far more realistic (stock Cellpose 0.68 -> 0.42,
   real 0.17), but on top of 1-3 labelled specimens it adds nothing on average at 10% or 25%; replicated over
   3 seeds, the apparent 10% gain vanished.
8. (Sprint) Labels matter more than synthetic volume: a second labelled specimen adds +0.03 AP@0.5; synthetic
   adds +0.002. The one exception is the smallest specimen (callus 3, 4 crops): +0.016, 3/3 seeds.
9. (Sprint) Over-sampling hard or failure-like cells (low wall contrast, LOSO misses) hurts (-0.009, -0.015).
10. (Sprint) On held-out TRAIN specimens, 78% of small cells and 42% of medium cells are not found; missed
    medium cells are smaller, more elongated and flatter-walled (same picture as on VAL).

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
**Confirmed 2026-10-24 (organizer representative, via Pratham):** callus masks are hand-drawn (with
tool support), the most trusted ground truth; masks that went through Cellpose are baseline material.
Leaf mask provenance is still unknown: don't report a leaf score as accuracy until the organizers confirm it.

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

### Our metric vs the team evalkit (important when comparing numbers)
| | Team evalkit (`harsha` branch; Adit and Samarth use it too) | Ours (`evaluate.py`) |
|---|---|---|
| What is scored | whole 12k samples | 18 windows (3072 px native, ≥ 30% labelled) |
| Resolution of the IoU | native (prediction upsampled) | 3x |
| Predictions outside the annotation | count as false positives (strict) | ignored (GT dilated 25 px) |
| Cells on the window edge | n/a (whole sample) | not scored |

Samarth's review measured that ≥ 99.5% of the tissue is annotated, so predictions outside the
annotation are real errors (cells on empty slide or debris). Our ignore rule therefore flatters our
numbers: **our 0.47-0.485 is not comparable with the team's ~0.40.** From 2026-10-24 13:00 every
model is also scored with the team evalkit (`team_eval.py`, which wraps an unchanged copy of
`evalkit.py`), on the team val (callus 1 + 2) and on our 4-sample val (1, 2, 6, 10).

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
| 10-24 12:50 | Read the team branches (`harsha`, `synthetic-pipeline`, `samarth`) | Pick the better direction | Team is ahead on method (strict metric, seeds, two-stage); converge on their split + evalkit (section 7) |
| 10-24 13:07 | Step 1: rescore our models + stock with the team evalkit (`team_eval.py`) | Make our numbers comparable | Wrapper reproduces team stock 0.150; our real-only 0.444 (3x) / 0.456 (ds2 + ds3) on team val, above team real-only 0.402-0.406 |
| 10-24 13:07 | `best.sh`: team crops (87 train) + 600-image mesh pretraining set; real-only 60 ep × 3 seeds vs pretrain → real 30 ep × 3 seeds (cpsam_v2), real-only 30 ep | User: two-stage vs real-only, 3 seeds, same budget | Running |
| 10-24 13:17 | `dino.sh`: cpdino stock sweep; cpsam (v1) real-only × 3 and two-stage × 3; niter 500/1000 | User: check cpdino, fine-tune from cpsam too, niter for large cells | cpdino failed (dinov3 not installed); cpsam v1 models trained (12-16 min each on L40S), scoring queued; cpsam_v2 at ds1 scored |
| 10-24 14:16 | `best2.sh` takes over from `best.sh` (driver stopped after step 2a); real-only 30 ep seeds 1-2 and 100 ep seeds 0-2 added | User: start two-stage at once; report 30 vs 60 vs 100 epochs | Done 15:06, section 7 |
| 10-24 14:19 | Two-stage cpsam_v2 seeds 0-2 inside the L40S hold (`ts_hold.sh`), checkpoint every 5 epochs (`train.py --save-every`) | A100 refused our account; other GPUs hours out | 21 min for all three side by side |
| 10-24 14:48 | Realism check (`realism.sh`): stock cpsam_v2 on real train crops vs our synthetic sets | Organizer hint: run the same model on synthetic data | Fakes far easier than real (section 7) |
| 10-24 15:06 | niter 500 / 1000 on `mesh_real_only` (dino.sh D) | Large cells | +0.007 with ds2 + ds3, within noise (section 7) |
| 10-24 15:27 | `ensemble_check.py`: best real-only vs best two-stage, cell-level errors + union / consensus voting | User: check the ensemble idea on saved VAL predictions before adding models | Mostly shared errors; union +0.002 (noise); keep single model (section 7) |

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

### Team branches compared (read 2026-10-24 ~12:50 from GitHub: `harsha`, `synthetic-pipeline` (Adit), `samarth`)
All three now use the team split (dev 9,3,4 · val 1,2 · test 5,7,8,11 · spare 6,10) and the team
evalkit. Numbers below: VAL callus 1 + 2 pooled, single pass at 3x unless noted.

| | Stock | Real only | Synthetic only | Synthetic + real mixed | Synthetic pretrain → real | Multi-scale |
|---|---|---|---|---|---|---|
| Harsha | 0.150 | PolyT 0.385; both 0.402-0.406 | 0.236-0.280 | 0.335-0.380 | 0.438 calibrated (seed 0), 0.412 uncalibrated; real-only at the same step count 0.400 | two-pass 3x+6x on the pretrained model 0.450 |
| Adit | 0.150 | 0.371-0.388 (3 seeds) | 0.216; naive renderer 0.154 | 0.355-0.366 | 0.369-0.404 (3 seeds; +0.009, p = 0.25) | 3x+6x 0.403 |
| Samarth | 0.150 | 0.341 → 0.401 after switching to the team's 512 px crops (they include background) | hand-built 0.168; learned painter (pix2pix) 0.277 | 0.302-0.321 (old recipe) | pending | 2x+3x+6x +0.006; small recall 0.15 → 0.22 |
| Ours (our lenient metric, callus 1 + 2 windows) | 0.154-0.159 | 0.387-0.412 | 0.231 | 0.422 | not run | ds2+ds3 0.429; mesh + ds2+ds3 0.439 |

TEST (callus 5, 7, 8, 11) was already scored once by Adit with the team evalkit, settings frozen
on val: stock 0.172, real-only 0.389, pretrain → real 0.401, synthetic + real (both) 0.400.

Where everyone agrees: real fine-tuning more than doubles stock; synthetic alone beats stock and
realism decides by how much; mixing synthetic into real training does not beat real-only;
multi-scale is a small real gain. Where the team is ahead: two-stage training (synthetic pretrain,
then real) is the most promising result (seed 0 only; Adit's seeds are smaller), Samarth's learned
painter is the strongest realism lever, and training crops must include background.

Also learned from them: Cellpose's `train_seg` reseeds numpy with the epoch number each epoch, so
runs without a seed offset draw the same patches. Our two "identical" real-only runs (0.474 vs
0.472) probably drew the same patches, so ±0.01 underestimates run-to-run noise; the team's
seeded runs vary by ±0.01-0.02. `train.py --seed` now applies the team's offset.

### Best of both (started 2026-10-24 13:07, `best.sh`)
Team recipe + team evalkit, with our guard, mesh synthetic and ds2+ds3 merge:
- Team crops: 512 px at 3x, ≥ 20% annotated (`make_crops.py --size 1536 --downsample 3 --min-coverage 0.2`).
- Start from `cpsam_v2`, fp32, batch 1, 100 patches per epoch, lr 1e-5, weight decay 0.1.
- Real-only, 60 epochs × 3 seeds vs mesh pretrain (30 epochs, 600 images) → real fine-tune
  (30 epochs) × 3 seeds: the same 6,000 steps. Plus real-only 30 epochs seed 0 (the team's budget).
- Every model scored with the team evalkit at 3x, the team two-pass (3x + 6x, cells ≥ 50k px²) and
  our ds2 + ds3 merge, on val 1 + 2 and on 1, 2, 6, 10. The team's own two-stage checkpoint is on
  their machines; `team_eval.py --channels polyt+dapi` can score it once copied to Hazel.

### Step 1 result: our models rescored with the team evalkit (2026-10-24, finished 13:49)
Strict team metric, whole samples, native resolution. Check: stock cpsam_v2 PolyT at 3x = **0.150**
on val 1 + 2, exactly the team's number, so the wrapper reproduces their scoring.

AP@0.5, team val (callus 1 + 2) | our 4-sample val (1, 2, 6, 10):
| Model (how it was trained) | 3x single | team two-pass 3x+6x | ds2 + ds3 | Recall S / M / L (3x, val 1+2) |
|---|---|---|---|---|
| Stock cpsam_v2, PolyT | 0.150 \| 0.182 | 0.168 \| 0.197 | 0.163 \| 0.193 | 0.02 / 0.18 / 0.45 |
| Stock cpsam_v2, both | 0.166 \| 0.209 | 0.186 \| 0.224 | 0.189 \| 0.213 | 0.04 / 0.21 / 0.24 |
| Real only, PolyT (`real_only_polyt_ds3`) | 0.420 \| 0.456 | 0.432 \| 0.472 | 0.429 \| 0.455 | 0.17 / 0.51 / 0.76 |
| Real only, both (`pilot_real_only`) | **0.444** \| 0.468 | 0.448 \| 0.475 | **0.456** \| 0.466 | 0.17 / 0.53 / 0.85 |
| Real only, both, repeat (`mesh_real_only`) | 0.442 \| 0.469 | 0.445 \| **0.476** | 0.452 \| 0.466 | 0.16 / 0.53 / 0.84 |
| Real + mesh plant-aware 50% (`mesh_plant50`) | 0.440 \| 0.466 | 0.448 \| 0.474 | 0.452 \| 0.468 | 0.16 / 0.52 / 0.79 |
| Real + mesh naive 50% (`mesh_naive50`) | 0.425 \| 0.460 | 0.432 \| 0.468 | 0.441 \| 0.459 | 0.15 / 0.50 / 0.83 |
| Synthetic only (`pilot_synth_only`) | 0.247 \| 0.290 | 0.258 \| 0.301 | 0.239 \| 0.282 | 0.08 / 0.31 / 0.70 |

Reading:
- Under the strict metric our real-only models score **0.44** on the team val, above the team's
  real-only (0.402-0.406) and level with their best two-stage run (0.438, seed 0; 0.450 two-pass).
  Our ds2 + ds3 merge gives 0.456. Our own metric had said 0.474: lenient, but not by much.
- Likely reasons ours trains better: 10,000 steps instead of 3,000, 1024 px crops (more context),
  and starting from cpsam rather than cpsam_v2. The new runs separate these (crops, init, steps).
- Synthetic data still doesn't move the score (mesh plant-aware 0.440 vs real-only 0.442-0.444).
- ds2 + ds3 helps on the team val (+0.008 to +0.012) but not on 1, 2, 6, 10; the team two-pass is
  the best mode on the 4-sample val (0.475-0.476). Large-cell recall is highest with two-pass (0.92-0.95).

### Two-stage vs real-only, and 30 / 60 / 100 epochs (finished 2026-10-24 15:06)
Team recipe (87 train crops, 512 px at 3x, 100 patches/epoch, batch 1, fp32), strict team evalkit,
3 seeds each, mean ± sd of AP@0.5. Two-stage = mesh pretrain 30 ep (600 images, seed 0) → real 30 ep:
the same 6,000 steps as real-only 60 ep. Seeds s0-s2 of two-stage ran together in one L40S hold;
real-only 100 ep ran on L40S (s2) and after the queue cleared (s0, s1).

| Init | Run | Team val 3x | Team val two-pass | Team val ds2+ds3 | Val 1,2,6,10 3x | two-pass | ds2+ds3 |
|---|---|---|---|---|---|---|---|
| cpsam_v2 | real-only 30 ep | 0.398 ± 0.008 | 0.409 | 0.410 | 0.417 | 0.427 | 0.431 |
| cpsam_v2 | real-only 60 ep | 0.421 ± 0.007 | 0.428 | 0.439 | 0.441 | 0.450 | 0.455 |
| cpsam_v2 | real-only 100 ep | 0.430 ± 0.009 | 0.436 | **0.448** | 0.447 | 0.455 | **0.464** |
| cpsam_v2 | pretrain 30 → real 30 | 0.400 ± 0.019 | 0.412 | 0.420 | 0.421 | 0.430 | 0.440 |
| cpsam | real-only 60 ep | 0.425 ± 0.014 | 0.430 | 0.435 | 0.452 | 0.460 | 0.452 |
| cpsam | pretrain 30 → real 30 | 0.409 ± 0.017 | 0.417 | 0.417 | 0.441 | 0.450 | 0.443 |
| (old recipe) | `pilot_real_only`, 100 ep, 1024 px crops | 0.444 | 0.448 | 0.456 | 0.468 | 0.475 | 0.466 |

Reading:
- Two-stage is 0.01-0.02 below real-only at the same steps, for both inits and every inference mode;
  with 3 seeds that is about 1-2 sd, so "no gain, maybe a small loss". Two-stage ≈ real-only 30 ep:
  the 3,000 synthetic pretraining steps add nothing; spent on real data they add ~0.02.
- More real training helps: 30 → 60 ep +0.023 (clear), 60 → 100 ep +0.006 to +0.009 (within noise).
- cpsam (v1) ≥ cpsam_v2 at 60 ep (+0.004 team val, +0.011 on 4 samples; within noise on team val).
- Best seeded models: real-only 100 ep with ds2 + ds3, 0.448 team val / 0.464 on 4 samples. The old
  1024 px-crop model is still a bit higher (0.456 / 0.466), so crop size may matter more than epochs.

### Realism check: stock Cellpose on real vs synthetic (finished 2026-10-24 14:53)
Organizer hint: run the same model on synthetic data. Stock cpsam_v2, DAPI + PolyT, ds3, each set
scored against its own masks (`evaluate.py`, lenient; `realism.csv`). TRAIN images only. The pilot sets
were rendered on the same 18 train masks as the real crops, so real vs pilot is a paired comparison.

| Images | n | AP@0.5 | AP@0.75 | Recall small / medium / large |
|---|---|---|---|---|
| Real train crops | 18 | **0.171** | 0.065 | 0.09 / 0.21 / 0.35 |
| Pilot plant-aware (same masks) | 150 | 0.519 | 0.339 | 0.28 / 0.62 / 0.68 |
| Pilot naive (same masks) | 150 | 0.047 | 0.017 | 0.05 / 0.05 / 0.07 |
| Mesh plant-aware | 300 | 0.681 | 0.524 | 0.40 / 0.92 / 0.86 |
| Mesh naive | 300 | 0.343 | 0.255 | 0.19 / 0.48 / 0.21 |

Reading: stock Cellpose finds the plant-aware fakes 3-4× easier than real images, so they are too clean
to teach the fine-tuned model much it doesn't get from real crops (consistent with every mixing and
two-stage result). The naive renderer is the opposite (harder than real on the same masks). A concrete
realism target for the renderer: stock-Cellpose AP on fakes ≈ real (~0.17-0.2), e.g. more noise,
debris, uneven or outline-like staining and blur, before the next synthetic run.

### niter 500 / 1000 at inference (dino.sh step D, finished 2026-10-24 15:17)
Model `mesh_real_only` (picked by dino.sh as the best fine-tuned model). Strict team evalkit, AP@0.5 / AP@0.75.

| niter | Team val 3x | ds2 (f2) | ds2 + ds3 | two-pass | Large recall 3x / two-pass |
|---|---|---|---|---|---|
| default (200) | 0.442 / 0.222 | 0.430 | 0.452 / 0.207 | 0.445 / 0.231 | 0.84 / 0.92 |
| 500 | 0.441 / 0.229 | 0.439 | 0.457 / 0.215 | 0.445 / 0.234 | 0.84 / 0.92 |
| 1000 | 0.440 / 0.230 | 0.440 | **0.459** / 0.216 | 0.444 / 0.234 | 0.84 / 0.92 |

Reading: more dynamics iterations do not raise large-cell recall at 3x or two-pass; they help the ds2 pass
(large recall at f2 0.67 → 0.74, AP 0.430 → 0.440), so ds2 + ds3 gains +0.007 and AP@0.75 +0.007-0.009.
Within noise, but free at inference.

### Ensemble check: do the best real-only and two-stage models make different errors? (2026-10-24 15:27)
User rule from 15:20: choose on VAL 1 + 2 only; callus 6 and 10 are diagnostics. `ensemble_check.py`
picked A = best real-only and B = best two-stage on VAL 1 + 2 (best mode each) from saved team_eval
predictions, then counted cells per sample and size bin (`runs_team/ens_*`). Decision rule fixed in the
script beforehand: score the voting rules only if the oracle bound beats A by >= 0.02 AP@0.5 on VAL 1 + 2.
Re-scoring A and B reproduced their team_eval numbers exactly.

A = `mesh_real_only_niter1000` ds2 + ds3 (0.4588), B = `ts1_two_stage_s2` two-pass (0.4349).
VAL 1 + 2, IoU 0.5 (2,321 GT cells):

| Size | GT | Both find | Only A | Only B | Neither | FP A (unique) | FP B (unique) |
|---|---|---|---|---|---|---|---|
| all | 2321 | 1089 | 232 | 81 | 919 | 558 (310) | 369 (121) |
| small | 234 | 33 | 19 | 2 | 180 | 147 (102) | 60 (15) |
| medium | 1915 | 913 | 207 | 63 | 732 | 377 (186) | 294 (103) |
| large | 172 | 143 | 6 | 16 | 7 | 34 (22) | 15 (3) |

| VAL 1 + 2 | AP@0.5 | AP@0.75 | Recall S / M / L | Diagnostic 6 + 10: AP@0.5 / AP@0.75 |
|---|---|---|---|---|
| A (single model) | 0.4588 | 0.2163 | 0.22 / 0.58 / 0.87 | 0.4807 / 0.2100 |
| B (single model) | 0.4349 | 0.2273 | 0.15 / 0.51 / 0.92 | 0.4867 / 0.2216 |
| Union (A + B cells < 50% inside A) | 0.4609 | 0.2150 | 0.22 / 0.60 / 0.92 | 0.4823 / 0.2091 |
| Consensus (A cells B confirms) | 0.4322 | 0.2277 | 0.14 / 0.49 / 0.84 | 0.4758 / 0.2270 |
| Oracle bound (A + every only-B cell, no new FP) | 0.4870 | 0.2438 | | 0.5100 / 0.2400 |

Reading: the two models mostly make the same errors. 919 cells are missed by both; B recovers only 81 of
A's 1,000 misses (8%), mainly medium cells and 16 large cells (the two-pass mode's strength). The oracle
bound (+0.028) passed the bar, but the union rule realises +0.002 AP@0.5 and -0.001 AP@0.75, within noise,
for twice the inference; consensus trades AP@0.5 (-0.027) for AP@0.75 (+0.011). Decision: keep the
strongest single model; no ensemble. Caveats: B differs from A in both training and inference mode, and A
is the best of ~20 model × mode choices on two samples, so its 0.459 is slightly optimistic. On the
diagnostic samples B is ahead of A (0.487 vs 0.481), another sign the ranking is within noise.

### Final-model ranking on all 4 VAL samples, seed-averaged (2026-10-24 15:40, `rank_val.py`)
User (15:40): rank on 1, 2, 6, 10, seed-averaged; don't decide from 1 + 2 alone (this replaces the 15:20
"select on 1 + 2" rule for the final choice). Strict team evalkit, AP@0.5 mean ± sd over seeds (AP@0.75).

| Family | n | 3x | two-pass | ds2 + ds3 |
|---|---|---|---|---|
| old recipe real-only 100 ep, 18 × 1024 px crops, init cpsam (`pilot`/`mesh_real_only`, repeat runs that drew the same patches) | 2 | 0.468 (0.219) | **0.475 ± 0.001** (0.229) | 0.466 (0.205) |
| same, niter 500 / 1000 (single run) | 1 | 0.470 | **0.477 / 0.476** | 0.469 / 0.472 |
| cpsam_v2 real-only 100 ep (team crops) | 3 | 0.447 ± 0.006 | 0.455 ± 0.006 | **0.464 ± 0.001** |
| cpsam real-only 60 ep | 3 | 0.452 ± 0.005 | **0.460 ± 0.006** | 0.452 ± 0.009 |
| cpsam_v2 real-only 60 ep | 3 | 0.441 ± 0.006 | 0.450 ± 0.005 | **0.455 ± 0.007** |
| cpsam two-stage (B family) | 3 | 0.441 ± 0.012 | **0.450 ± 0.013** | 0.443 ± 0.003 |
| cpsam_v2 two-stage | 3 | 0.421 ± 0.013 | 0.430 ± 0.014 | **0.440 ± 0.006** |
| cpsam_v2 real-only 30 ep | 3 | 0.417 ± 0.011 | 0.427 ± 0.011 | **0.432 ± 0.005** |

Choice: the old 18-crop recipe (`mesh_real_only`) with the team two-pass, default niter (niter 500/1000
differ by ±0.001). Its best mode differs by group: two-pass on all 4 samples, ds2 + ds3 on 1 + 2 alone.
Caveat: no independent seeds yet for this recipe; `final.sh` adds them.

### cellprob_threshold × min_size sweep on the chosen model (2026-10-24 15:41, `sweep_masks.py`)
`mesh_real_only`, team two-pass, VAL 1, 2, 6, 10. Network run once per sample and scale; masks rebuilt from
the flows per cellprob; min_size applied at native resolution. The default row reproduces team_eval per
sample to ±0.0004.

| | AP@0.5 range over the grid | Best in range (0-300 px) | Default |
|---|---|---|---|
| All 4 VAL | 0.473-0.477 | cellprob -0.5, min_size 300: 0.4769 / AP75 0.2301 | 0.4762 / 0.2304 |
| VAL 1 + 2 | 0.441-0.448 | cellprob -0.5, min_size 300: 0.4467 | 0.4454 |
| 6 + 10 | 0.495-0.499 | cellprob -1, min_size 150: 0.4989 | 0.4983 |

Reading: flat. Small-cell TP/FP (all 4) 233/208 at default, 233/204 at the best setting; even min_size
2,000 px (beyond the range) doesn't help, because the small false positives are the same size as small
true cells. Cellpose-SAM's cell-probability map is steep, so cellprob barely changes what is kept.
Keep the defaults; small-cell false positives need a model-side fix.

### What the cells both models miss share (2026-10-24 15:47, `missed_cells.py`, VAL 1 + 2)
A = `mesh_real_only` niter 1000 ds2 + ds3, B = `ts1_two_stage_s2` two-pass; 919 GT cells missed by both
at IoU 0.5 (180 small, 732 medium, 7 large). Features per cell at native resolution, intensities scaled to
each sample's 1st-99th percentile. Contact sheets: `figs/missed_cells/missed_<size>_<k>.png` (target
yellow, A cyan, B red) and `ref_found_<size>_1.png` (100 random cells both find).

Medium cells (the bulk), median, missed by both vs found by both:

| | Missed by both | Found by both |
|---|---|---|
| PolyT wall contrast (band − interior) | **0.020** | 0.054 |
| DAPI wall contrast | **0.011** | 0.035 |
| PolyT / DAPI mean inside | 0.37 / 0.23 (brighter) | 0.28 / 0.15 |
| PolyT texture (cv inside) | 0.13 (flatter) | 0.18 |
| Eccentricity / solidity | 0.92 / 0.87 (elongated, less convex) | 0.81 / 0.91 |
| Area (native px²) | 14,100 | 17,300 |
| Touching neighbours | 6 | 6 |

How A fails on them: no prediction 40% (370), merged into a bigger cell 27% (245), split 16%, partial
outline 18%. Small missed cells are mostly merged (94 of 180); medium mostly no prediction (330 of 732).
Visually: missed cells sit in hazy, out-of-focus or bright diffuse regions where the wall is faint or
absent, often elongated cells in files, sometimes next to saturating hotspots; found cells have crisp,
continuous bright walls around dark polygonal interiors. A few missed outlines don't follow any visible
wall (annotator judgement in blurry areas).
For the renderer: our fakes draw clear walls (stock Cellpose finds them 3-4x easier than real). The hard
real cases are weak-wall, bright-filled, elongated, packed cells under haze/blur. **Leakage note:** these
statistics are from VAL cells. Use them only qualitatively (which kinds of cells to render); set the
renderer's numeric targets from the same features measured on TRAIN crops (callus 9/3/4), as the guard
requires for calibration.

### FINAL RESULT (`final done` 2026-10-24 18:24; all 15 arm models + pretrain scored)
Same recipe and scoring as below; 3 seeds per arm; team evalkit; AP@0.5 mean ± sd (AP@0.75).

| Arm (18-crop recipe, init cpsam) | Epochs | All 4 VAL, two-pass | All 4 VAL, 3x | VAL 1 + 2, ds2 + ds3 | VAL 1 + 2, two-pass |
|---|---|---|---|---|---|
| real-only | 100 | **0.475 ± 0.003** (0.230) | 0.466 ± 0.004 | 0.446 ± 0.004 | 0.440 ± 0.001 |
| two-stage: mesh synthetic 100 → real 100 | 200 | **0.475 ± 0.002** (0.229) | 0.468 ± 0.003 | 0.446 ± 0.000 | 0.441 ± 0.002 |
| real + mesh synthetic 50% | 200 | 0.473 ± 0.001 (0.228) | 0.467 ± 0.001 | 0.457 ± 0.002 | 0.446 ± 0.001 |
| real-only | 200 | 0.469 ± 0.006 (0.220) | 0.465 ± 0.005 | 0.458 ± 0.005 | 0.445 ± 0.013 |
| real-only | 300 | 0.464 ± 0.004 (0.212) | 0.456 ± 0.003 | 0.442 ± 0.006 | 0.443 ± 0.007 |
| mesh pretrain only (no real) | 100 | 0.242 | 0.201 | 0.162 (1 + 2: n/a) | |

Conclusions:
- **Final model (user's rule: all 4 VAL samples, seed-averaged):** real-only 100 ep and two-stage tie at
  0.475 (AP@0.75 0.230 vs 0.229). Choose **real-only 100 ep, team two-pass, default cellprob/min_size**
  (`fr_real_e100_s*`; simplest, half the steps, no synthetic needed). Report the two-stage as equal.
- **Synthetic data, matched compute (200 ep):** two-stage +0.006 and mixing +0.004 over real-only 200 ep on
  all 4 samples (≈ 1 sd of real-only 200 ep, 3 seeds each): synthetic data offsets the overfitting of
  longer real-only training but does not beat the best real-only budget. On VAL 1 + 2 the order differs
  (real-only 200 ep and mixing best with ds2 + ds3, 0.457-0.458): no arm wins on both groups, so no
  significant synthetic gain.
- **Longer real-only training overfits** the 18 crops: 0.475 → 0.469 → 0.464 for 100 → 200 → 300 ep.
- Pending: real-only 500 ep × 2 seeds when the H100 hold starts (`final_h100.sh`).

### Final runs (started 2026-10-24 15:44, `final.sh`, `final_h100.sh`): partial results at 17:47
On the chosen 18-crop recipe (`crops_callus_ds3/train`, init cpsam, DAPI + PolyT, 100 patches/epoch, batch 1),
seeds 0-2 per arm, each its own L40S job (scoring partly moved to A10/A30 at 17:14 to get past the L40S
limit). Team evalkit (strict), AP@0.5 mean ± sd over seeds (AP@0.75). Training time per 100 ep: 19-26 min
on an L40S (slower per step than the 512 px team crops: bigger images to augment).

All 4 VAL samples (1, 2, 6, 10), the final-choice group:

| Arm | Seeds scored | 3x | two-pass | ds2 + ds3 |
|---|---|---|---|---|
| real-only 100 ep | 3 | 0.466 ± 0.004 | **0.475 ± 0.003** (0.230) | 0.466 ± 0.003 |
| real + mesh synthetic 50%, 200 ep | 2 of 3 | 0.468 ± 0.001 | **0.473 ± 0.002** (0.228) | 0.468 ± 0.001 |
| real-only 200 ep | 2 of 3 | 0.462 ± 0.000 | **0.466 ± 0.002** (0.220) | 0.464 ± 0.003 |
| real-only 300 ep | 3 | 0.456 ± 0.003 | **0.464 ± 0.004** (0.212) | 0.453 ± 0.005 |
| two-stage: mesh 100 ep → real 100 ep | 0 (training, ~18:10) | | | |
| mesh pretrain only (100 ep, no real) | 1 | 0.201 | 0.242 | 0.162 |

VAL 1 + 2 only (team val), for comparison with the team's numbers:

| Arm | 3x | two-pass | ds2 + ds3 |
|---|---|---|---|
| real-only 100 ep | 0.431 ± 0.002 | 0.440 ± 0.001 | **0.446 ± 0.004** |
| real + mesh synthetic 50%, 200 ep (2 seeds) | 0.442 ± 0.002 | 0.446 ± 0.002 | **0.458 ± 0.001** |
| real-only 200 ep (2 seeds) | 0.439 ± 0.006 | 0.439 ± 0.009 | **0.456 ± 0.005** |
| real-only 300 ep | 0.440 ± 0.004 | **0.443 ± 0.007** | 0.442 ± 0.006 |

Reading so far (to be redone when all seeds are in):
- Seeds now exist for the chosen recipe: real-only 100 ep two-pass 0.475 ± 0.003 on all 4 VAL samples,
  matching the old unseeded run (0.475). This is the best arm on the final-choice group.
- Longer real-only training hurts on all 4 samples: 100 → 200 → 300 ep = 0.475 → 0.466 → 0.464 (two-pass):
  the model overfits the 18 real crops. So the 500-epoch H100 runs are unlikely to help (the user chose to
  keep the H100 hold anyway).
- At the same 200 ep, adding synthetic is +0.007 over real-only (0.473 vs 0.466, all 4 samples; 2 vs 2 seeds),
  plausibly as a regulariser against overfitting, but it does not beat real-only at 100 ep.
- The ranking flips between groups: on VAL 1 + 2 with ds2 + ds3, synthetic 200 ep (0.458) and real-only
  200 ep (0.456) are above real-only 100 ep (0.446). Differences between the top arms are ~0.01, near the
  noise; the final choice follows the user's rule (all 4 samples, seed-averaged).

**Update 18:12** (all 4 VAL samples, two-pass AP@0.5): real-only 200 ep s1 0.476 → real-only 200 ep
0.464 / 0.476 / 0.467 = **0.469** (3 seeds); two-stage (mesh 100 → real 100) s0 0.475, s1 0.478 =
**0.477** (2 of 3). At the matched 200-epoch budget: two-stage 0.477 ≥ real + synthetic 0.473 ≥ real-only
0.469; real-only 100 ep 0.475 is level with the two-stage. So on this recipe synthetic data helps relative to
spending the same steps on real data only, but not relative to stopping real-only training at 100 ep; all
gaps are ≤ ~1-2 sd.
Still to come: synthetic 200 ep s0 and two-stage s2 (scoring queued, moved to A10 at 18:13),
then `final done` with `runs_team/final_rank_*.md`; real-only 500 ep × 2 seeds when the H100 hold starts
(no start estimate at 17:47; it is first in line for gpu17's H100s).

### Sprint: make synthetic data useful (started 2026-10-24 18:45; user brief "Final Research Sprint")
Goal: show (if the evidence supports it) that synthetic images reduce the need for labelled real specimens.
Results table + plot are rebuilt by `sprint_report.py` (`runs_team/sprint_report.md`,
`figs/sprint/annotation_efficiency.png`); local review copy in `review/`.

**Phase 1 audit (no change to the baseline):**
| Question | Answer |
|---|---|
| Real data / meshes | 18 crops of 1024 px at 3x: callus 9 (7 crops), 4 (7), 3 (4). Old synthetic: mesh slices of 20 im tips, sam 1-2, root (callus.ply held back, leaf never) |
| Normalisation | Cellpose normalises each whole image once, per channel, 1st-99th percentile (`normalize_default`), before patching; absolute intensities do not matter, relative structure does |
| Patch selection | per epoch `np.random.seed(epoch [+ 1000 x seed])`, then `nimg_per_epoch` (100) images drawn with `train_probs`; each a random 256 px crop after a random 0.75-1.25 scale + rotation/flip (`rescale=False`, `scale_range 0.5`). A synthetic canvas counts as much as a real 1024 px crop |
| Synthetic % -> updates | `--synth-share s` = share of the per-image draw probability; batch 1, so share of optimizer steps. Realised share is recomputable exactly (real crops come first in the list): 25% planned = 23.9% realised for seed 0 |
| Masks dropped | none: `train.py` uses `min_train_masks=1` and skips (and reports) images with fewer masks before computing shares |
| Scale / geometry | real median whole-cell diameter 36.6 px at 3x; old mesh slices sized to the 10th-50th percentile (21-37 px), so smaller and denser (737 vs 263 cells/Mpx) and rounder (ecc 0.73 vs 0.88) |
| Boundary convention | real hand-drawn masks touch their neighbours (97% of outline pixels have another cell within 1 px); old mesh slices 73%, v5 warped/mesh mix 81% |
| Wall profile (new) | real brightness is flat for ~4 px inside the outline, then falls slowly; old v4 draws a thin sharp wall line (falls within 5 px) |

**Phase 2 renderer v5 (`render_cal.py`, measured by `realism_stats.py`):** per image a real calibration crop is
the reference (blur, noise, illumination, background, raw range); per cell the joint appearance vector (interior,
wall ridge, texture cv, broken-wall fraction, both stains) is copied from a size-matched real cell of that crop,
then spatially ordered by a smooth field (regional brightness, not cell-by-cell); broad measured wall profile;
wall gain solved so the image's median ridge equals the reference's; noise topped up to the reference's.
Geometry: half warped real masks (rotation, anisotropic scale, shear, elastic), half mesh slices; labels
warped with nearest neighbour (exact). Iterations v5.0-v5.4 fixed patchwork, speckle, black outlines (previews
`figs/sprint/paired_real_v4_v5.png`). TRAIN-only statistics, distance to real (W1 / IQR, mean over features;
24 images): per cell v5 0.42 vs old v4 1.40; per image v5 0.70 vs v4 3.74. Hazy reference crops give
low-structure fakes (as the real hazy crops are).

**Design (fixed before results):** every arm init cpsam, DAPI + PolyT, 100 ep x 100 patches = 10,000 steps,
synthetic patches replace real ones; team evalkit on VAL 1,2,6,10 (3x + two-pass) + lenient evaluate.py.
- Phase 3 (3 specimens): A real-only (= fr_real_e100_s0-2), B 10% v5, C 25% v5 (3 seeds), D 25% old v4, H 25%
  hard-case v5; best of B/C/D/H at seed 0 gets 3 seeds.
- Phase 4: 6 subsets of 1-2 specimens (`crops_sub/<c9|c3|c4|c93|c94|c34>`) x {real-only, +25% v5 calibrated
  and mesh-sliced on THE SAME specimens only (`synth/cal_<subset>`)} x 3 seeds.
- Phase 5: LOSO failures on TRAIN (2-specimen model predicts the third) -> failure-weighted appearance draw,
  same masks/seed/count as `cal_c934` (`synth/tgt_c934`), 25%, 3 seeds; compared with C.

**Realism, full sets (TRAIN only):** stock cpsam_v2 (fixed reference) on each set's own masks, lenient kit:
real train crops 0.171 AP@0.5, old v4 mesh 0.681, old v4 on real masks 0.519, **new v5 0.422**, v5 hard 0.440
(matched IoU real 0.73, v5 0.87): v5 is harder than v4 but still ~2.5x easier than real; the gap is medium-cell
recall (0.53 vs 0.21) and outline accuracy. Distribution distance to real (150 images, `runs_realism/c934_summary.md`):
per image old v4 3.89, v5 0.70; per cell 1.47 vs 0.92. Visually v5 is closer but still recognisably synthetic
(flat cell patches). The hard-case weighting did not make the set harder for stock Cellpose.

**PRESENTATION PREP (2026-10-25 05:00-06:00):** `review/PRESENTATION_BRIEF.md` collects the story, every experiment,
pitfalls, image index and contributions. `showcase_figs.py`: (models) VAL 1 + 2 overlays of stock / ours 100 + 200 ep
(two-pass and + Adit's inference) / Adit v3 (Samarth's saved VAL predictions of `final_candidates/adit_v3`), windows
picked from ground-truth density only; the pooled AP recomputed from these exact predictions reproduces the tables
(e.g. ours 100 ep 0.459 / 0.424, ours 200 ep + Adit 0.519 / 0.445 on callus 1 / 2; Adit v3 callus 1 0.514); (leaf)
4 held-out leaf_2 blocks x 6 models, logged as a leaf access; (synth) 18 TRAIN crops x 6 renderers. Each part:
all-model grid + every pair. Adit v3 model + vendored dinov3 copied to the hack04 VM; Samarth's figures copied locally.

**LEAF EXPERIMENT (user approved 2026-10-25 03:30; design fixed before any leaf pixel or score was read):**
Question (user): teammates see ~0.14 on leaf for both stock and our callus model; can callus + leaf, or everything in
one model, solve leaf? Data: leaf_1 (43,553 x 93,517 px) and leaf_2 (48,995 x 98,933), DAPI + PolyT, uint32 masks
(provenance unconfirmed: possibly MERSCOPE's automatic segmentation, checked with mask_provenance.py and reported).
Root has only 3D stacks (no 2D masks) and nodule was ruled unusable, so "everything" = callus + IM + SAM (+ leaf).
- Protocol: the frozen callus split is unchanged. Leaf is used in a 2-fold design: fold 1 trains on leaf_1 and tests on
  leaf_2, fold 2 the reverse, each with its own split file (`splits_leaf/fold_<k>/split.json`, own lock, `--split`).
- Leaf eval set (`leaf_stats.py`): per leaf, 6,000 x 6,000 native blocks with >= 20% labelled pixels; 12 per leaf
  drawn with seed 2026. Scored like the strict team evalkit (native resolution, every predicted cell counts,
  AP = TP / (TP + FP + FN), same size bins), pooled per leaf. Each scoring run logged in logs/test_access.log.
- Leaf scale: downsample factor so the TRAINING leaf's median cell diameter matches callus at 3x (37 px); a factor
  sweep (2, 3, 4, 6 + that factor, plus two-pass) on existing checkpoints is reported as a diagnostic.
- Arms (100-epoch real-only recipe, init cpsam, equal patch share per organ): L0 no training: stock cpsam_v2,
  callus-only fr_real_e100_s0-2, callus + IM + SAM tx_imsam25_s0-2 (existing); L1 callus + leaf_k (50/50); L2 callus +
  IM + SAM + leaf_k (25% each); L3 callus + IM + SAM (33% each, L2's control without leaf). Seed 0 first, then 1-2.
  Each arm scored on the held-out leaf AND on callus VAL 1 + 2 / 1, 2, 6, 10 (strict), to see the cost on callus.
- RESULT (04:40; `leaf_report.py` -> `runs_team/leaf_report.md`; scripts leaf_stats.py, leaf_eval.py, leaf_arm_job.sh,
  leaf_arms.sh): leaf median cell 188 / 180 px vs callus 118 -> factor 5 for both leaves; 7,587 / 8,485 cells;
  13-14% of each leaf labelled; raster_order 0.55 (not raw Cellpose ids). Held-out leaf AP@0.5, both leaves pooled,
  two-pass 5x + 10x: stock 0.063; callus only 0.210 ± 0.004; callus + IM + SAM 0.215 ± 0.002 (75/12.5/12.5) and
  0.209 ± 0.003 (33% each, n 2); L1 callus + leaf 0.444 ± 0.003; L2 everything in one 0.432 ± 0.005. Callus VAL 1 + 2:
  0.440 / 0.442 / 0.438 / 0.434 / 0.433; all 4 VAL 0.475 / 0.472 / 0.463 / 0.468 / 0.460. One labelled leaf doubles
  leaf AP (medium recall 0.14 -> 0.45, large 0.66 -> 0.93; small 0.06 unchanged) for ~-0.006 on callus; other tissues
  don't help leaf; everything in one is slightly worse than callus + leaf. 22 leaf scoring runs in logs/test_access.log.
  Each arm took ~15 min (train + callus eval + leaf eval) on L40S / H200 / RTX 6000 Pro.

**NEW INFERENCE TECHNIQUES (2026-10-25 03:15; `infer_new.py`, `infer_f1.py`, `runs_team/sprint_new_report.md`):**
the HANDOFF "QUEUED FOR LATER" plan, on top of Adit's multiscale + TTA, same 2 checkpoints, settings fixed before the
run (one change made after a CPU unit test, before any GPU run: N2a score threshold 0.5 -> 0.366, because at 0.5 a
cell seen at one scale could never pass). GPUs: 2 L40S holds + 1 L40S + 1 H200 via `new_worker*.sh` task queue.
Δ AP@0.5 vs our model + Adit (e100 VAL 1+2 / e100 all 4 / e200 VAL 1+2 / e200 all 4): N1 shifted-grid +0.003 / +0.002 /
-0.004 / -0.002; N2a confidence fusion -0.010 / -0.008 / -0.004 / -0.002; N2b confident small 2x -0.007 / -0.005 /
-0.002 / -0.003 (N2c all small 2x identical); N3 cross-scale split +0.003 / +0.000 / +0.003 / -0.001; N4a/b flow fusion
-0.06 / -0.05 / -0.06 / -0.04 (large recall 0.95 -> 0.64); N4c -0.001 / -0.001 / -0.000 / -0.000; N5 PolyT-model cells
-0.005 / -0.004 / +0.001 / -0.001; C1 shift + small -0.004 / -0.002 / -0.007 / -0.005; N6 + native 1x small cells
-0.015 / - / -0.009 / - (VAL 6/10 dropped early: low value). Verdict: no technique beats Adit's inference beyond noise;
small cells are a model limit (the 2x and 1x passes don't detect them), not an inference one. Inference engineering stops.

**INFERENCE ENGINEERING + LAST ARMS (2026-10-25 02:40; `review/RESULTS_ALL.md`, `runs_team/sprint_ms_report.md`):**
Adit's multiscale/TTA/CLAHE pipeline ported to our 2-channel cpsam checkpoints (`infer_ms.py`, no retraining, team
two-pass reproduced to ±0.001). VAL 1 + 2: `fr_real_e100_s2` 0.441 -> 0.469 (multiscale) / 0.467 (+TTA+CLAHE);
`fr_real_e200_s1` 0.458 -> 0.472 (multiscale) / 0.483 (+TTA) / 0.482 (+TTA+CLAHE). All 4 VAL: 0.477 -> 0.493 and
0.476 -> 0.494. Gain = medium-cell recall (+0.05) at slightly lower precision; small-cell recall ~unchanged; single
checkpoint per row (the e200 seed was best of 3 on VAL 1 + 2: optimistic). This is inference engineering, not a
synthetic gain. IM + SAM 25%, 3 seeds: VAL 1 + 2 +0.002 ± 0.011, all 4 VAL -0.003: not replicated. Sprint arms with
ds2+ds3 on VAL 1 + 2: 10% +0.003, 25% +0.002, targeted -0.001 (within noise). Team comparison is on VAL 1 + 2 only
(Adit trained on callus 6, 10). Next (user-approved plan, HANDOFF "QUEUED FOR LATER"): new inference techniques.

**TEAM PROTOCOL VIEW (2026-10-25 00:10; strict team evalkit on VAL callus 1 + 2 only; `review/RESULTS_ALL.md`
top section, `runs_team/sprint_report_team_val_1_2.md`):** the user's team flagged that the headline numbers average
callus 1, 2, 6, 10. On 1 + 2 only: real-only 100 ep 0.440 two-pass / 0.446 ds2+ds3; best family real-only 200 ep
ds2+ds3 0.458 ± 0.005, tied with real + 50% mesh synthetic 200 ep 0.457 ± 0.002. Sprint: 10% +0.002 ± 0.014, 25%
-0.001, failure-targeted -0.004, hard -0.017; one specimen + synthetic -0.006 (callus 3 0.419 -> 0.419: its 4-sample
gain came from VAL callus 10); extra real tissue IM +0.000, SAM -0.005 (seed 0). No synthetic or extra-tissue gain on
the team's val. Sprint models rescored at ds2+ds3 on 1 + 2 by `rescore_t12.sh` (tags `<name>_t12`).
Extra-tissue seed 0 on all 4 VAL: IM 0.473 (+0.001), SAM 0.471 (-0.001); below the +0.005 bar, no more seeds.

**SPRINT RESULT (22:40; 3 paired seeds everywhere except D/H/T; full tables `review/RESULTS_ALL.md`):**
- 10% v5 on all 3 specimens: seeds +0.010 / -0.006 / -0.009 -> 0.473 ± 0.008 vs 0.475 ± 0.003, paired
  -0.002 ± 0.010 (1/3 up). The seed-0 0.482 was one favourable run. 25% v5: -0.004 ± 0.003 (0/3 up).
  Hard-case 25% -0.009 (s0), failure-targeted 25% -0.015 (s2; s0-1 running), old v4 25% +0.000 (s0).
- Annotation efficiency (25% v5 from the same specimens): 1 specimen 0.437 -> 0.439, 2 specimens 0.466 -> 0.467,
  3 specimens 0.475 -> 0.471. One specimen + synthetic stays below two real specimens. Only callus 3 (4 crops)
  gains reliably: 0.402 -> 0.418, +0.016 ± 0.007, 3/3 seeds (small recall 0.14 -> 0.18; lenient 0.398 -> 0.426);
  callus 4 loses (-0.009 ± 0.005, 0/3), callus 9 flat.
- Per seed, 10% arm (real-only / +10% / Δ): s0 0.472 / 0.482 / +0.010 (mostly VAL callus 1, +0.032);
  s1 0.474 / 0.469 / -0.006; s2 0.478 / 0.469 / -0.009; AP@0.75 0.230 vs 0.230. 25% arm: -0.003 / -0.001 / -0.008.
- One-specimen pairs (real -> +25% v5, 3 seeds each): callus 3 0.402 -> 0.418 (+0.016 ± 0.007, 3/3 up; small
  recall 0.14 -> 0.18; VAL callus 10 0.375 -> 0.410), callus 9 0.447 -> 0.447, callus 4 0.462 -> 0.453 (-0.009, 0/3).
  Two-specimen pairs: 9+3 0.466 -> 0.468, 9+4 0.461 -> 0.460, 3+4 0.472 -> 0.471.
- Hold incident: 7 arms in the H100 hold ran CPU-starved (1 CPU each) for 75 min and were resubmitted elsewhere;
  hold steps now get 4 CPUs (HANDOFF 21:15). Second H100 hold 1539999 cannot start before Tue 27 Oct (`gpu` QOS
  pool full); 6 h jobs are not allowed on `gpu_partners` for our account (short_gpu = 2 h).
- Decision: keep the real-only 0.475 model. Claim for judges: calibrated synthetic images are measurably more
  realistic and help when labelled data is very scarce (one small specimen), but do not replace labelled specimens.
- LOSO failures on TRAIN (2-specimen model on the third): small cells 78% not found (half merged), medium 42%;
  missed medium cells are smaller, more elongated, flatter-walled (`runs_realism/loso_summary.md`).

**Results at 20:20 (two-pass AP@0.5 all 4 VAL, official; `runs_team/sprint_report.md`):**
| Arm | Result | Paired vs real-only |
|---|---|---|
| B 10% v5, 3 specimens, s0 | 0.482 (AP@0.75 0.231; VAL 1+2 0.458) | +0.010 (1 seed; seeds 1-2 queued by the fixed rule) |
| C 25% v5, 3 specimens, s0 / s2 | 0.469 / 0.471 | -0.003 / -0.007 |
| D 25% old v4, s0 | 0.472 | +0.000 |
| callus 3 only: real 0.399 (2 seeds) vs +25% v5 0.416 (1 seed) | small recall 0.14 -> 0.19 | +0.017 (pending seeds) |
| callus 9 only: real 0.447 (3) vs +v5 0.448 (2) | | +0.003 ± 0.010 |
| callus 4 only: real 0.463 (2) vs +v5 0.446 (1) | worse on VAL callus 1 | -0.017 (pending seeds) |
Both kits, old candidates (official two-pass / lenient): two-stage 0.475 / 0.480, mix 50% 200 ep 0.473 / 0.475,
real-only 200 ep 0.469 / 0.464.

**Early results (19:33, single seeds, two-pass AP@0.5 all 4 VAL):** real-only 1 specimen: callus 9 0.452,
callus 4 0.460, callus 3 0.395 (4 crops); 2 specimens 0.461-0.474; 3 specimens 0.475. D (old v4 25%) s0 0.472
= its control A s0 0.472.

### Extra REAL tissue: does adding IM / SAM / nodule crops help callus? (started 2026-10-24 23:20)
This is extra REAL data, not synthetic: a gain here would not show that synthetic generation helps.

**Audit (`tissue_audit.py` -> `runs_tissue/audit.json`; TRAIN samples only, leaf and TEST never read):**
| Tissue | Usable | Stains | Masks (label-order score) | Labelled coverage | Native cell diam -> at training scale | Crops (>= 20% labelled) |
|---|---|---|---|---|---|---|
| IM | 13 (im_14: no 2048 px crop; im_15 no mask, not in split) | DAPI + cellwall | automatic (0.97-1.00) | 14-64% | im_1-6 ~47 px -> 23 px; im_7-14 ~75 px -> 37 px (ds 2) | 105 (2048 px native, ds 2) |
| SAM | 2 (sam_3-7 unlabelled, not in split) | cellwall | likely manual (0.47, 0.60) | 82-90% | 89 px -> 44 px (ds 2) | 24 |
| nodule | 3 | one combined DAPI-cellwall stain | automatic (1.00) | 4-9% | 20-26 px (p90 ~70-76), ds 1 | 36 (then excluded) |
| root | 5 | cellwall z-stacks (3D) | 3D label stacks | 20-36% (middle plane) | 31-36 px | not used (3D; images are stacks) |
| leaf | TEST organ | - | - | - | - | excluded |

**Channel harmonisation into the [DAPI, PolyT] slots (recorded in `crops_tissue/<organ>/harmonisation.txt`):**
IM [dapi, cellwall]; SAM [cellwall, cellwall]; nodule [dapi_cellwall, dapi_cellwall]. Cellpose normalises each
channel per image (1-99th percentile), so raw intensity ranges (IM cellwall 1-80 vs SAM 86-44,358) do not matter.

**Nodule excluded after the preview sheets (`figs/sprint/tissue/compare_callus_im_sam_nodule.png`), before any
result:** nodule_1 crops are blank (saturated image) but carry masks; nodule_2 crops include empty tiled slide with
stray outlines; nodule_3 labels a few cells among many unlabelled ones. Training on it would teach "cell =
background". IM and SAM previews look clean (masks cover the visible tissue).

**Design (fixed before results):** control `fr_real_e100_s0-2`; arms = same recipe, 10,000 steps, 25% of patches
from the extra tissue via `train.py --aux --aux-share 0.25` (callus 75%, equal per callus specimen: the same callus
exposure as the 25% synthetic arms); IM + SAM arm splits the 25% equally. Seed 0 first; paired Δ >= +0.005 vs
`fr_real_e100_s0` -> seeds 1-2. Strict team evalkit (two-pass, VAL 1, 2, 6, 10), AP@0.75, small recall, per sample.
Driver `sprint_tissue.sh`; report section "Extra REAL tissue" in `sprint_report.py`.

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
| Our `evaluate.py` ignores predictions outside the annotation | Numbers more lenient than the team's | All new scoring with the team evalkit (`team_eval.py`) |
| Cellpose reseeds numpy every epoch | Unseeded "repeat" runs drew the same patches; noise underestimated | `train.py --seed` with the team's offset |
| cpdino: `cellpose/vit.py` hides a failed `import dinov3` | Import test passed, model build fails (`NameError: dinov3_vitl16`); cpdino sweep produced nothing | Not fixed yet: install dinov3 into an overlay (HANDOFF.md section 3) |
| RTX 6000 Pro nodes had no free CPUs | GPU jobs asking for 8 CPUs never started | Moved to L40S with 4 CPUs |

## 10. Open questions and next steps
- [x] Pilot result: no overall change; plant-aware helps small cells slightly (section 7).
- [x] Rescore everything with the team evalkit (step 1, section 7).
- [x] Two-stage (mesh pretrain → real) vs real-only, 3 seeds each, from cpsam_v2 and cpsam: no gain (section 7).
- [x] Real-only 30 / 60 / 100 epochs, 3 seeds: 30 → 60 helps, 60 → 100 within noise.
- [x] Realism check: stock Cellpose finds plant-aware fakes far easier than real.
- [ ] Make the renderer harder until stock-Cellpose AP on fakes ≈ real, then redo the mixing / two-stage run.
- [ ] cpdino sweep + conditional fine-tune: blocked on dinov3.
- [x] niter 500 / 1000 on the best fine-tuned model: +0.007 via the ds2 pass, within noise.
- [x] Ensemble of best real-only + best two-stage: mostly shared errors, no gain; keep one model.
- [ ] ds2 + ds3 on the team's own two-stage checkpoint (needs a copy on Hazel).
- [ ] Scaling curve: 1, 2, 3 real samples with and without synthetic (playbook arm 7).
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
| tmux | `psi-best`, `psi-dino`, `psi-hold` on login01 (current); older `psi-v2` on login02, `psi-ms`, `psi-mesh` on login01 |
| Team-evalkit scores, one folder per model | `code/ncpsi_v2/runs_team/<tag>/` (`summary.json`, `rows.jsonl`, `preds/`) |
| Team crops, mesh pretraining set | `code/ncpsi_v2/crops_team_ds3/`, `synth/mesh_pre_ds3/` |

### Scripts (all in `code/ncpsi_v2/`)
| Script | What it does |
|---|---|
| `pipeline_v2.sh` | freeze split v2 → crops → baseline sweep → real-only training → evaluate → compare |
| `pilot.sh` | 3-pass check; render pilot sets; 3-way fine-tune comparison |
| `multiscale.sh` | real-only model on ds2/ds1 crops, merge sweep onto ds3; synthetic-only run |
| `mesh.sh` | slice meshes, render plant/naive, 3-way comparison |
| `ms_mesh.sh` | ds2 + ds3 merged inference for the mesh-run models |
| `best.sh` | team-evalkit rescoring; team crops; real-only vs two-stage (cpsam_v2), 3 seeds each |
| `dino.sh` | cpdino sweep (blocked); cpsam v1 real-only vs two-stage, 3 seeds; niter 500/1000 |
| `best2.sh`, `ts_hold.sh` | took over from `best.sh` after step 2a; two-stage seeds in the L40S hold; 30/100-epoch seeds |
| `realism.sh` | stock cpsam_v2 on real train crops vs synthetic sets (`realism.csv`) |
| `ensemble_check.py` | cell-level complementarity of two models + union / consensus voting (`runs_team/ens_*`) |
| `team_eval.py`, `evalkit.py` | strict team scoring (evalkit copied unchanged from the `harsha` branch) |
| `render.py`, `mesh_slice.py`, `multiscale.py`, `plot_synth.py`, `mask_provenance.py` | new tools (README) |
