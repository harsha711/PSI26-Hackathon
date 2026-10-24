# Team 4 live notes
_Last updated: Fri Oct 23, 11:20 pm EDT_

Plain-language notes for Harsha. Written by the scribe agent until 10:07 pm; since then kept up by the main agent.
All times are EDT (the VM clock is UTC, which is 4 hours ahead).

**Goal:** PSI Hackathon, Advanced Track. We make synthetic DAPI/PolyT microscopy images from plant-cell masks.
We fine-tune Cellpose-SAM on them and aim to segment real callus images better than stock Cellpose.
Judging: 50-point rubric at 11:30 am Sunday, presentation at 1 pm.

## Right now
- **Training (GPU): synth_plus_real_polyt** (synthetic + real, 50/50), the headline comparison against real_only_polyt.
  Started ~11:16 pm; estimated done ~12:15 am (inference: same speed as real_only_polyt, not yet measured for 687 pairs).
- **Transcript step 0** (tmux window `txcheck`): waits until synth_plus_real_polyt has finished loading (RAM peak), then checks
  transcript coordinates against masks and PolyT on DEV 9, 3, 4. Results in `runs/tx_check.json`, figures `figs/tx_align_*.png`.
- **Queue after that (overnight, ~1 h each):** naive_plus_real, synthrg_plus_real, real_only_dapi, real_only_both,
  synth_plus_real_rf25, real_only_5smp, synth_v2b_plus_real_both, then the synth_only_polyt rerun. Done ~9–10 am.
- **Disk:** idle again since hacker_04's rsync stopped (~10:15 pm). **RAM is now the tight resource** (15 GB, no swap, teammates use ~5 GB).

## Results so far (validation: callus 1+2)
| Run | AP@0.5 | AP@0.75 | Recall small | Recall medium | Recall large |
|---|---|---|---|---|---|
| Stock, PolyT 3x | 0.150 | 0.070 | 0.02 | 0.18 | 0.45 |
| Stock, PolyT 6x | 0.135 | 0.089 | 0.01 | 0.11 | 0.64 |
| Stock, PolyT+DAPI 3x (best single pass) | 0.158 | 0.073 | 0.04 | 0.20 | 0.22 |
| Stock, two-pass PolyT+DAPI 3x + 6x (best stock) | 0.179 | 0.093 | 0.04 | 0.21 | 0.45 |
| **real_only_polyt, 3x** | **0.385** | **0.194** | 0.12 | 0.45 | 0.73 |
| real_only_polyt, 6x | 0.308 | 0.172 | 0.01 | 0.31 | 0.83 |
| **real_only_polyt, two-pass 3x + 6x (cells ≥ 50k px²)** | **0.399** | **0.209** | 0.12 | 0.45 | 0.89 |

**In plain words:** fine-tuning on only 87 real crops from 3 samples more than doubles stock Cellpose (0.150 → 0.385).
Small cells are still the weak spot (recall 0.12); giant cells are now found well in two-pass mode (0.89).
**The bar for the synthetic runs is now ~0.39–0.40, not 0.15.** The question becomes: does adding synthetic data beat real-only?

How to read it: AP = matched cells / (matched + missed + extra), so 1.0 is perfect. Recall = share of real cells found (overlap IoU ≥ 0.5).
Small / medium / large = under 5,000 / 5,000–100,000 / over 100,000 pixels² at full resolution.
Trained runs are PolyT and are scored at 3x and 6x, so compare them first with the two PolyT rows.

## What each experiment tests
All runs: PolyT unless noted, 30 epochs × 100 images, 3x downsampling, scored on validation callus 1+2 at 3x and 6x.
1. **synth_only_polyt:** synthetic only (tissues + mesh sections). No real labels used. Can synthetic data alone teach the model?
2. **real_only_polyt:** real development crops only (callus 9, 3, 4). The few-label reference.
3. **synth_plus_real_polyt:** synthetic + real, sampled 50/50. The headline comparison against run 2.
4. **naive_plus_real_polyt:** same as 3, but with the naive renderer (flat cells, no plant biology). Does realism matter?
5. **synthrg_plus_real_polyt:** like 3, plus synthetic images rendered on real development masks.
6. **real_only_dapi:** real only, DAPI channel.
7. **real_only_both:** real only, PolyT + DAPI together.
8. **synth_plus_real_polyt_rf25:** synthetic + real, but only 25% real.
9. **real_only_polyt_5smp:** real only, 5 samples (adds spares 6 and 10). Shows what more labels buy.
10. **synth_v2b_plus_real_both:** two-channel synthetic (renderer v2b) + real. Compare with 7.
11. **synth_only_polyt (rerun, end of queue):** the first attempt was killed for lack of RAM (see Timeline, 10:18 pm).

## Timeline (newest first)
- **11:16 pm** real_only_polyt finished: **AP@0.5 0.385 at 3x, 0.399 two-pass** (stock: 0.150 / 0.179). synth_plus_real_polyt started loading.
- **11:13 pm** Transcript step 0 queued (tmux `txcheck`), gated to start after the next run has finished loading.
- **11:12 pm** Widening check done (`runs/stat_range_check.json`). Leave-one-sample-out over DEV 9, 3, 4 + spares 6, 10:
  a range built from 4 samples covers the 5th for almost every image statistic (3–9% of crops outside, ~5% expected).
  **No blanket widening.** Six borderline statistics (wall contrast, background brightness and noise, PolyT glow) get a small
  extension, on the harder side only. Misses are spread over samples 3, 4, 6, 10; no single odd sample.
- **~11:00 pm** Transcript data found: MERSCOPE files for all 11 samples (gene, score, x, y; ~200k–850k transcripts each).
  The `_filtered` files keep only transcripts under the masks. The organizers' viewer treats x = column, y = row, native pixels.
- **10:50 pm** Queue fix deployed. `train_arms.py` now normalises each image one at a time (bit-identical result, ~2.5 GB less
  peak RAM); measured peak 4.1 GB at 387 pairs, ~6.5 GB expected at 687. `run_chain.sh` now reports real exit codes.
  synth_only_polyt re-appended to the end of the queue.
- **10:18 pm** **synth_only_polyt was killed** while Cellpose prepared its 600 pairs (shell message `Killed`; no model, no results).
  Cause is an inference: out of RAM (Cellpose held raw, padded and normalised copies at once, plus teammates' ~5 GB; no swap).
  The chain logged `exit=0` because of a bug in `run_chain.sh`, so the crash was hidden.
- **10:18 pm** Difficulty probe done: stock Cellpose AP@0.5 is 0.155 on real DEV crops, 0.34–0.35 on our synthetic crops,
  0.53–0.71 on the naive crops. Realistic synthetic is harder than naive but still ~2x easier than real.
- **10:15 pm** hacker_04's rsync stopped; disk idle again. All synthetic sets and caches done.
- **10:03 pm** Smoke test v2 still running after 32 min. Its model file took ~16 min to write (9:41–9:57 pm), and it is still waiting on the disk.
- **10:02 pm** Cache: development callus 9 done (mask + both channels).
- **by 10:03 pm** Renderer v2b re-measure done (7 real crops). DAPI background now in the real range on 5 of 5 crops (was 2 of 5).
  DAPI cell brightness still too high (1 of 7 in range). Wall contrast is better than v1 but mostly still outside the real range (1–3 of 7).
- **9:45 pm** Smoke test v2 still finishing, mostly waiting on the disk rather than computing.
- **9:44 pm** Training changed to save the model only once, at the end (see Decisions).
- **9:44 pm** Renderer v2 adjusted: DAPI background range lowered (0.3–1.2 down to 0.1–0.6). Stats being re-measured.
- **9:41 pm** Renderer v2 finished. Synthetic DAPI no longer draws bright walls everywhere, and the dense core now looks like real DAPI.
  DAPI tissue and background are still too bright on most crops. Measured against 7 real crops, v2 is closer to real than v1 on wall and rim brightness, but further off on background.
- **9:40 pm** Cache: validation callus 2 done (both channels).
- **9:37 pm** Scribe started these notes.
- **9:33 pm** Naive synthetic sets done (300 tissue + 300 sections). Real-geometry sets now wait for the development-mask cache.
- **9:31 pm** Training queue restarted as v2 (cached images, precomputed flows). Smoke test on 8 synthetic pairs started.
  The first queue's real_only_polyt run (started 9:15 pm) was dropped in favour of the faster version.
- **~9:23 pm** Cache warm-up started.
- **9:15 pm** First smoke test passed (1 epoch on callus 9, plumbing check only, not a result). First queue started.
- **8:55 pm** Stock Cellpose baseline sweep finished: 3 inputs × 5 scales on validation, plus two-pass merge tuning.
- **Earlier evening (compressed):**
  - ~8:05 pm: data split fixed, before any results.
  - Mask check: all 11 masks complete; none look like raw Cellpose output.
  - Built by three agents: renderer v1 (PolyT realistic, DAPI too wall-heavy); recursive-division tissue generator
    (Harsha's idea; 50 masks matching real cell sizes and neighbour counts); mesh slicer (50 sections of callus.ply).
  - 300 synthetic crops each of tissues and sections, plus naive copies on identical mask crops.
  - Disk contention found. hacker_02 stopped their job; hacker_04's rsync copy continues. Added the image cache in response.

## Decisions and why
- **Split fixed before any results** (random draw, seed 2026), so the final test score is honest.
  Development 9, 3, 4 (tuning + real training crops). Validation 1, 2 (choosing settings).
  Test 5, 7, 8, 11 (scored once, at the very end). Spare 6, 10. callus_9 is the organizers' tutorial sample.
- **PolyT-only stays the main experiment.** PolyT renders look realistic. Renderer v2 improved DAPI, but DAPI tissue and background are still too bright.
- **Two-channel synthetic run only if earned (9:44 pm).** It joins the end of the queue only if the re-measured v2 DAPI stats land in the real range.
- **Save the model once, at the end of each run (9:44 pm).** Each save writes 1.2 GB, and the shared disk only writes about 4 MB/s right now.
- **3x downsampling for training.** The T4 GPU fits one image per batch (~0.9 s each), so each run takes about 1 h.
  A coarse 6x pass is kept because giant cells are found only at coarse scales.
- **Naive renderer on identical mask crops.** The realism test then changes only how images are drawn, not the cell shapes.
- **Cache the huge images.** The shared disk is the bottleneck, so each 12,000 × 12,000 image is read only once.
- **Restarted the queue at 9:31 pm** with the cached version, rather than letting the slower first queue run on.
- **synth_only_polyt runs first.** It needs no real crops, so it does not wait on the cache. (Killed at 10:18 pm; rerun moved to the end.)
- **Fix the RAM crash instead of shrinking the runs (10:50 pm).** Keeps all arms at 600 synthetic pairs, so they stay comparable;
  the new loading path gives bit-identical training arrays.
- **New working rule (11:08 pm, in AGENTS.md / CLAUDE.md):** evaluate first, verify first, and report inferences as inferences.
- **Transcripts join the plan (10:45 pm), steps 0–3:** 0 check alignment; 1 score segmentations by how transcripts get assigned
  to cells (CPU only, biggest win); 2 synthetic transcripts in the generator; 3 transcript density as a third input channel
  (only if 0 is clean and time allows). Develop on DEV, choose on validation, test transcripts only in the final test run.
- **Calibrated synthetic appearance (Harsha's "ranged set" idea, 10:50 pm):** measure real image statistics, render many candidate
  parameter sets, keep only those whose statistics fall in the real range. Wraps the frozen renderer; new set `data/synth_cal_*`.
- **Widening decided by data, not a rule of thumb (11:12 pm):** no blanket widening; small harder-side extension on six statistics.
- **Channels (11:27 pm).** The generator already outputs DAPI + PolyT + mask for every pair; only most *training* runs are PolyT-only
  (synthetic DAPI was off: v2 DAPI cell brightness and wall contrast in the real range on 1 of 7 crops; stock Cellpose gained little
  from DAPI: 0.158 vs 0.150). Changes: (1) the calibrated synthetic set is **two-channel from the start**, accepted only if both
  DAPI and PolyT statistics fall in the real range; (2) the headline channel is chosen by data: if real_only_both beats
  real_only_polyt overnight, the headline switches to two channels; (3) slides show both channels either way (side-by-sides,
  DAPI realism before/after calibration, two-channel results next to PolyT, decreases included).

## Next up
- ~11:30 pm: transcript step 0 results. If aligned, start step 1 (assignment metric on validation, CPU only).
- ~12:15 am: synth_plus_real_polyt vs real_only_polyt (0.385 / 0.399 to beat), overall and by cell size.
  If it does not beat real-only, the pitch shifts to "which cell sizes synthetic helps" and "does realism matter" (naive run).
- Overnight: rest of the queue, done ~9–10 am.
- Saturday morning: read results and choose on validation (including real_only_both vs real_only_polyt for the headline channel);
  build the **two-channel** calibrated synthetic set + probe + 1 training run; transcript step 2.
- Saturday midday: transcript step 3 if earned. Saturday evening: freeze settings, single test run (with transcript metrics), figures.
- Sunday: slides; 11:30 am judging; 1 pm presentation.
