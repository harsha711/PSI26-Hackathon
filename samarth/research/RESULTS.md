# Results log

Every finished run goes here, good or bad. Use the entry format in `.claude/skills/eval-protocol/SKILL.md` §5.
Scores come from the held-out **test** strip only after a run is final; use **val** while tuning.

<!-- R01 will be the stock Cellpose baseline. -->

## G01 Generator v1 built  (2026-10-24, Mac M4, no GPU)
- Code: `psi/measure.py`, `psi/geometry.py`, `psi/render.py`, `psi/make_dataset.py`, `psi/viz.py`
- **Measure:** ~10 s per callus sample. Results in outputs/measure/callus_{9,1}.json + PNG.
- **Geometry:** vectorized slicing, 0.15 s per section (root mesh). Calibrated size/stretch.
  - Synthetic eqd p5/25/50/75/95 ≈ 19/29/43/60/104 vs real 19–23/28–34/38–45/53–62/128–133 (working px).
  - Aspect p50/90 ≈ 1.95/3.4 vs real 2.0/3.9–4.2.
  - Gaps: the large-cell tail is short, and the root mesh makes regular cell rows unlike irregular callus.
- **Render:** 12 switchable layers.
- **Dataset:** 500 tiles (256², [PolyT, DAPI]) from 250 sections in **40 s with 8 workers** → outputs/synth/v1. Bit-exact reproducible from (seed, index).
- **Visual check:** outputs/samples/v1*.png.
  - Fixed after v1.0: dark gaps between cells, salt-and-pepper texture, rims too soft.
  - Remaining: root-mesh geometry, inclusions look like small sharp dots, real DAPI differs more from PolyT than ours.
- **Verdict:** a plausible v1, ready for a first fine-tune once GPU time is available. Not yet scored.

## G02 Generator v1.3, audited against real tiles  (2026-10-24)
- Audit tool: `psi/analyze.py` (same statistics on synthetic tiles and on 150 real working-scale tiles each from callus_9 / callus_1; values are p10 / median / p90).
- Fixes from the v1 audit:
  - softer rims (floor 0.45–0.9)
  - bigger size tail ((1.5, 4.0), p = 0.35)
  - tiles must be ≥ 80% tissue
  - nucleus rate not widened in wild mode, capped at 25%
- Dataset: 598 tiles from 300 sections in 70 s (8 workers) → outputs/synth/v1.3. No broken tiles.

| statistic | v1 synth | **v1.3 synth** | real callus_9 | real callus_1 |
|---|---|---|---|---|
| PolyT wall / 10 px inside | 1.19 / **1.92** / 4.24 | 1.06 / **1.34** / 1.95 | 0.82 / 1.24 / 1.68 | 0.97 / 1.46 / 1.78 |
| edge contrast | 1.14 / 1.72 / 3.00 | 1.04 / 1.31 / 2.02 | 0.85 / 1.55 / 2.45 | 1.05 / 1.66 / 2.34 |
| per-tile median cell eqd | 28 / 37 / **57** | 29 / 40 / **68** | 28 / 36 / 98 | 32 / 41 / 98 |
| tissue fraction | 0.66 / 0.87 / 0.96 | 0.83 / 0.92 / 0.97 | 0.89 / 1.00 / 1.00 | 0.80 / 1.00 / 1.00 |
| cell brightness CV | 0.31 / 0.47 / 0.69 | 0.30 / 0.49 / 0.72 | 0.28 / 0.39 / 0.63 | 0.33 / 0.47 / 1.09 |
| DAPI–PolyT corr | 0.49 / 0.73 / 0.89 | 0.42 / 0.66 / 0.83 | 0.41 / 0.70 / 0.92 | 0.54 / 0.91 / 0.99 |

- Verdict:
  - **The rim/edge contrast is now in the real range** (it was ~2× too strong, the worst flaw).
  - The big-cell tiles improved but are still short (68 vs 98). The real fix is the callus mesh.
  - Edge contrast is now slightly *below* real (1.31 vs 1.55–1.66). That's acceptable; it makes training harder, not easier.
  - The nucleus-fraction statistic was dropped from the table: the per-tile Otsu detector is unreliable (it flags bright cytoplasm on real tiles too).
- Visible leftovers (outputs/samples/v1.3_contact_sheet.png):
  - ~5% of tiles are so blotchy that cells are hard to see.
  - Inclusions still look like small sharp dots.
  - Some cells are strongly green-only or magenta-only.

## E01 Hazel job 1 v3: stock baselines on VAL, difficulty probe, synthetic set v3  (2026-10-24, job 1528700, L40S, 41 min)
- Team split (DEV 9,3,4 · VAL 1,2) and team metric AP@0.5 = TP/(TP+FP+FN). All DEV + SPARE samples loaded on Hazel.
- Stock Cellpose-SAM on VAL 1+2 (pooled; F1 with a 95% bootstrap CI):

| run | AP@0.5 | AP@0.75 | F1 [CI] | recall S/M/L |
|---|---|---|---|---|
| PolyT+DAPI 3× | **0.160** | 0.075 | 0.291 [0.226, 0.348] | 0.06 / 0.20 / 0.20 |
| PolyT 2× | 0.152 | 0.061 | 0.288 [0.227, 0.353] | 0.08 / 0.21 / 0.22 |
| PolyT 3× | **0.150** | 0.071 | 0.278 [0.227, 0.342] | 0.02 / 0.18 / 0.44 |
| PolyT 4× | 0.148 | 0.089 | 0.269 [0.215, 0.350] | 0.01 / 0.14 / 0.59 |
| PolyT 6× | 0.139 | 0.089 | 0.246 [0.184, 0.335] | 0.01 / 0.11 / 0.62 |

- **Cross-check passed:** PolyT 3× = 0.150 (harsha 0.150), PolyT+DAPI 3× = 0.160 (harsha 0.158).
- **Scale trade-off:** a finer scale (2×) finds more small cells, a coarser one (6×) more large ones. A multi-scale merge (D5) could take the best of both.
- **Difficulty probe** (stock AP@0.5 on 300 tiles): real DEV 0.168 · our synth_v3 **0.262** (harsha: real 0.155, his synthetic 0.34). Our tiles are harder than harsha's, but still easier than real.
- Synthetic v3: 3,103 tiles from 1,600 sections (callus + leaf + im + sam + root meshes), 0 broken. Audit: in range, except synthetic cells are ~20% too big at the median (eqd 46 vs 36–41 real) → fewer cells per tile (17 vs 26).
- **Decision (made before any fine-tuned result):** jobs 2–3 train and score at **3×**, not job 1's automatic pick of 2×. 0.152 vs 0.150 is well inside the noise, the synthetic tiles are calibrated to 3×, and harsha's references are at 3×. Code: `job1.train_f()`.
- Caveat: the audit's real reference includes callus_1 (now VAL). It's only a statistics comparison and nothing trains on it, but move it to DEV-only before tuning the generator further.

## E02 Multi-scale merge, first look (2026-10-24 03:40, Mac dry run; stock model on VAL callus_1 only)
- `cp.merge_scales`: predict at several scales, keep each cell from the scale where its size suits Cellpose best (~35 px across), place best-first on free pixels.
- Sanity check: a one-scale "merge" (6× only) reproduces plain 6× exactly (AP 0.137 = 0.137) for 4 models.
- Stock Cellpose-SAM, PolyT, callus_1: plain 6× **0.137** · plain 3× 0.162 (Hazel, E01) · **merged 3×+6× 0.179** (recall S/M/L 0.04 / 0.20 / 0.55 vs 0.02 / 0.13 / 0.49 at 6×). Paired ΔF1 vs plain 6×: [+0.040, +0.119].
- Preliminary: one sample, and not yet compared against plain 3× with a paired CI. `job4_fair` runs the real test (2×+3×+6× and 2×+6× vs plain 3×, stock + fine-tunes, both VAL samples).

## E03 Hazel job 3: D2 painter (pix2pix) trained + rendered; fine-tunes still to run  (2026-10-24, job 1530372, L40S, 47 min)
- Painter data: stride 192 gave only 337 DEV tiles → re-cut at stride 128: 777 train / 102 held out (bottom rows of each DEV sample).
- Training: 58,849 steps × batch 16 in 40 min (~1,200 passes over the data). Train L1 fell 0.19 → 0.063.
- **The GAN half did nothing:** discriminator loss ≈ 0.000 and G_adv ≈ 1.0 from minute 2 on. The discriminator won outright, so the painter learned from the pixel-match (L1) loss alone. Expect smoother, less textured images than a working GAN would give.
- **Memorized:** L1 with true brightness ranks: train 0.064 vs held-out 0.331 (5×).
- Still, painting held-out DEV masks gives realistic-looking statistics (p10/med/p90, real vs D2): cell_cv 0.48 vs 0.41; edge_contrast 1.64 vs 1.52; wall/interior 1.26 vs 1.31; DAPI–PolyT corr 0.51 vs 0.67.
- Painting job 1's 3,103 masks (synth_d2): edge_contrast **1.17** vs real 1.55–1.66 (walls too soft); 0 broken tiles.
- **Difficulty probe:** stock AP@0.5 on D2 tiles **0.157** ≈ real DEV 0.168 (synth_v3 0.262). The first painter whose tiles are about as hard as real ones. But "hard" could also mean blurry or wrong, so look at `v3/figs/d2_heldout.png` and `samples/synth_d2_contact_sheet.png` before reading much into it.
- d2_finetune crashed before training (bug below). Re-submitting job 3 resumes at d2_finetune, so the painter doesn't retrain.
- **Bug (also killed job 2 at 3 min, before any training):** the speed check trained into `v3/tmp_speed/`. Cellpose creates only the last folder level, so it failed when `tmp_speed` didn't exist. Never caught locally because QUICK mode skips the speed check. Fixed: `cp.finetune` now creates the folder first, and the speed check uses a per-job folder and adopts a speedcheck.json another job wrote meanwhile. Local test of the non-QUICK path passed (folder created, budget written, second call reuses it).
- **Second audit (08:20) of the code paths QUICK mode doesn't exercise:**
  - Cellpose writes its checkpoint to the final model name every 10 epochs. A timed-out training (or one still running in another job) therefore looked finished: resume would skip it, and job 4's multi-scale step could score a half-trained job-2 model under job 2's run name. Now training writes `<name>_partial` and renames it at the end.
  - The speed-check budget file is created exclusively, so concurrent jobs share one budget.
  - Per-model budget 22 → 18 min, so 4-model job 4 menus fit the 1:55 limit. Nothing had trained under the old value.
  - job4_fair's ft_real_eq dropped, since it would duplicate job 2's (now uncapped) ft_real. Fair runs after jobs 2-3, because it merges their models.

## E04 Teammates' results we can use (read 2026-10-24 ~08:40 from GitHub `synthetic-pipeline`, Adit, H100; team split, VAL 1,2, team metric, Harsha's evalkit)
| arm (PolyT, 3×) | VAL AP@0.5 | small / med / large recall |
|---|---|---|
| stock | 0.150 | (harsha) |
| real only, 3 seeds | 0.388 · 0.371 · 0.380 (mean 0.380) | 0.12 / 0.46 / 0.73 |
| synthetic pretrain → real, 3 seeds | 0.404 · 0.369 · 0.393 (mean 0.389; +0.009, p=0.25, n.s.) | 0.13 / 0.47 / 0.75 |
| synthetic + real mixed 50/50 | 0.366 (PolyT+DAPI 0.363) | 0.16 / 0.47 / 0.74 |
| synthetic only (calibrated renderer, mesh sections) | **0.216** | 0.09 / 0.37 / 0.62 |
| synthetic only, naive renderer | 0.154 (≈ stock) | 0.05 / 0.20 / 0.52 |
| two-pass merge 3×+6×, real-only model | 0.403 (vs 0.388 plain 3×) | 0.13 / 0.46 / 0.89 |

- **Seed noise ≈ ±0.01 AP** (real-only spread 0.371–0.388). Any of our differences smaller than ~0.02 is noise.
- **Synthetic alone helps (0.216 vs 0.150), and realism is what helps:** the naive renderer gives ≈ stock. But adding synthetic to real hasn't beaten real-only yet, in mixing or in pretraining.
- **Small cells are the bottleneck** (recall ~0.13 at 3×, ~0 at 6×); large cells gain from 6×. A 3×+6× merge gave +0.015. Our job4_fair adds 2× for the small cells.
- Budget differs from ours: Adit trains 30 epochs × 100 crops of 512 px (4.3 min); we train ~25–40 epochs × 800 tiles of 256 px (~18 min). Compare directions, not absolute values.
- PJ's update (relayed by the user, not on GitHub): real-only ≈ 2× stock (AP 0.474, so a different split, scale or metric than ours); adding fakes changes nothing overall but slightly helps small cells; extra coarse passes hurt. Their fakes reuse the same 18 real masks; next they plan finer scales and mesh-slice shapes, which our v3 set already has.

## E05 Cell-size mismatch, measured per cell (2026-10-24 09:15, Mac; leads to job 5)
- Per-cell equivalent diameter at 3× (cells ≥ 300 native px), p5/25/50/75/95:
  - real callus_9 (DEV): **19.5 / 28.4 / 37.9 / 52.6 / 132.7**; small-cell share (< 26.6 px = team bin < 5,000 native px²) **0.20**
  - v3 recipe on the tutorial mesh: 20.1 / 34.3 / **51.7** / 84.9 / 166.6; small share **0.14**
- Shrinking every cell by 0.70 → 18.2 / 27.0 / 38.9 / 63.2 / 118.8, small share 0.24. The median matches, with a slightly richer small-cell end.
- Job 5 fits the factor on Hazel instead: real DEV 9,3,4 vs 300 sections from the actual mesh mix, factor = median ratio. It then rebuilds job 1's set with only that change (synth_v4) and fine-tunes ft_synth4 / ft_mix4.

## E06 Hazel jobs 2 (partial) + 3: first fine-tune results  (2026-10-24, jobs 1534194 / 1534274, L40S; VAL 1+2 pooled, team metric, PolyT 3×)
Same budget for every model: 10 epochs × 800 images = 1,000 steps at batch 8 (speed check 129 ms/img; ~12–14 min per model). Training data: real = 402 DEV tiles (9,3,4); synthetic = job 1's 3,103 mesh-section tiles.

| model | trained on | AP@0.5 | AP@0.75 | recall S / M / L | ΔF1 vs stock [95% CI] |
|---|---|---|---|---|---|
| stock | — | 0.150 | 0.071 | 0.02 / 0.18 / 0.44 | — |
| ft_synth | hand-built painter (D1) tiles | 0.168 | 0.061 | 0.03 / 0.24 / 0.68 | [+0.063, +0.129] |
| **ft_d2** | **learned painter (D2) tiles, same masks** | **0.277** | 0.100 | **0.22** / 0.39 / 0.60 | [+0.150, +0.260] |
| ft_real | real DEV tiles | **0.341** | 0.172 | 0.15 / 0.46 / 0.71 | [+0.227, +0.329] |
| ft_d2mix | D2 + real (real oversampled to 1:1) | 0.321 | 0.148 | 0.10 / 0.44 / 0.74 | [+0.207, +0.311] |
| ft_mix | D1 + real (real oversampled to 1:1) | 0.302 | 0.145 | 0.11 / 0.42 / 0.74 | [+0.195, +0.297] |

Per sample: ft_real 0.351 / 0.331 · ft_d2 0.318 / 0.235 · ft_d2mix 0.320 / 0.323 · ft_mix 0.297 / 0.307 (job 2 done 09:40, 46 min).

- **Finding 1, painter realism decides usefulness:** same masks, same budget; learned painter 0.277 vs hand-built 0.168 (+0.11). Consistent with Adit's naive (0.154) vs calibrated (0.216) renderer.
- **Finding 2, synthetic-only D2 is the best small-cell model:** small recall 0.22 vs 0.15 real-only. Large cells are weaker (0.60 vs 0.71), and precision is lower (callus_1 P 0.72, callus_2 0.55).
- **Finding 3b (job 2), 1:1 mixing hurts:** ft_mix 0.302 vs ft_real 0.341 (−0.039, beyond the ±0.02 noise band); ft_d2mix loses less (−0.020). Both mixes drop small recall to 0.10–0.11. Ablations therefore run in mix mode (pre-registered gate: ft_synth − stock = +0.018 < 0.03).
- **Finding 3, mixing hasn't helped yet:** ft_d2mix 0.321 vs ft_real 0.341 (−0.020, inside the ±0.01–0.02 noise band; paired CI vs ft_real not yet computed). Mixing also lost the small-cell gain (0.10). Hypothesis: real annotations draw small cells differently from mesh-section labels, and with real oversampled 7× the real convention wins.
- **Recipe note:** our ft_real (0.341) sits ~0.04 below the team's real-only (0.371–0.388, Adit 3 seeds), though stock matches exactly (0.150). Likely cause: with 10 epochs, Cellpose's 10-epoch LR warm-up covers the whole run (also 256-px tiles vs 512-px crops). All our arms share the recipe, so in-house comparisons are fair. Compare against our ft_real, not the team's 0.385. A recipe fix (more, shorter epochs) is a separate test.
- Caveat for slides: the D2 painter learned its style from real DEV images, so ft_d2 is "new geometry in a learned real style", not zero-real-data.
- Next candidates: (A) size-based fusion of two models (small cells from ft_d2, the rest from ft_real), inference only; (B) D2 painting the size-matched v4 masks (job 5).

## E07 Pre-registered before any result: size-based fusion (job4_fair) + learned painter on size-matched masks (job 5)  (2026-10-24 ~09:55)
- **Fusion rule (fixed now, not tuned on VAL):** "small" = the team bin, native area < 5,000 px² (`evaluate.TEAM_AREA_BINS[0]`). `cp.fuse_by_size(base, donor)`: place the base's non-small cells, then the donor's small cells on free pixels (drop a cell if > 20 % of it is already taken, as in `merge_scales`), then the base's own small cells where still free. Donor = ft_d2 at plain 3×.
  - `ft_real_polyt_fuse_d2small`: base = ft_real at plain 3×.
  - `ft_real_polyt_ms236_fuse_d2small`: base = ft_real's 2×+3×+6× merge.
  - **Reading rule:** fusion counts only if it beats **ft_real's own ms236 merge** with a paired CI excluding 0. Merging any two predictions can help by itself, so plain ft_real is not the bar. Target column: small-cell recall.
  - Sanity (Mac): fusing with an empty donor reproduces the base exactly (True).
- **Job 5, new arm ft_d2v4:** job 3's learned painter paints every size-matched synth_v4 mask (`synth_d2_v4`). Same budget. Pairs:
  - ft_d2v4 vs ft_d2: cell-size effect, same painter.
  - ft_d2v4 vs ft_synth4: painter effect, same masks.
  - ft_d2v4 vs ft_real.
- Both are chosen after seeing VAL results (E06). TEST stays sealed and is scored once on the final pick.

## E08 Why our real-only trails the team's: diagnosis + what it means (2026-10-24 ~10:00; independent skeptic review, no new runs)
- Recipe difference (from `origin/harsha:pipeline/train_arms.py`):
  - real tiles: ours 256 px, ≥90 % annotated, 402 tiles · team 512 px, ≥20 % annotated, 87 crops.
  - optimizer: ours batch 8, 1,000 steps, all inside Cellpose's 10-epoch LR warm-up · team batch 1, 3,000 steps, 20 epochs at full LR.
  - Both fp32 training (train_seg casts bf16→fp32, checked) and PolyT 3×.
- **Main cause: tile selection.** Recall matches the team (ours 0.15/0.46/0.71 vs 0.13/0.46/0.73), so the gap is false positives. Our ignore-rule AP (~0.395) − strict AP (0.341) ≈ 0.05 ≈ the whole gap. The strict metric counts predictions in unannotated tissue as errors. The team's crops (cut by Cellpose into random 256-px windows) teach "unannotated = background"; ours never show unannotated tissue. **Secondary cause:** ~5× smaller learning-rate integral, which shows mostly in AP@0.75 (0.172 vs 0.191).
- What survives a stronger recipe:
  - painter realism (0.168 → 0.277) ✅
  - ft_d2's small-cell advantage, a recall effect ✅
  - **"mixing hurts" is confounded** ⚠️ Synthetic tiles label every cell, real annotation is partial, so a 1:1 mix conflicts under the strict metric. Claim only "mixing hurts under partial annotation". Pretrain→real avoids the conflict.
- Reporting rules from here:
  - Give ignore-rule AP next to strict AP for every synthetic arm.
  - Compare with the team's 0.385 only through a reproduced team-recipe arm.
  - Read mix-mode ablation nulls as low power (gate measured under the starved recipe), and label lowdata results "old recipe".
  - VAL now picks both the recipe and the model, so the headline is the single TEST number.
- **Pre-registered:** job4_fair and job5 run on the current recipe (valid within-recipe tests). If a recipe-v2 rerun happens (designed and on hold: recipe 2×2 test, then finals under the winner, with the pick rule = highest pooled strict AP and paired CI vs ft_real excluding 0), the v2 numbers are the ones that count.

## E09 Recipe test (job 6): design + pre-registered rule (written 2026-10-24 ~10:30, BEFORE any result)
- Question: why is our real-only 0.341 when the team's is 0.371–0.388 (E08)? It's a 2×2 on real DEV 9,3,4 only, scored on VAL 1,2 at 3×:

| | our tiles (256 px, stride 192, ≥90 % annotated, ≥5 cells, min_train_masks 5) | team tiles (512 px, stride 512, ≥20 % annotated, ≥3 cells, min_train_masks 1) |
|---|---|---|
| our optimizer (batch 8, 10 × 800 from speedcheck.json) | ft_real (job 2: 0.341) | r3_tiles |
| team optimizer (batch 1, 30 × 100) | r4_train | r2_team (Harsha's recipe; reproduction check, expect ~0.38) |

- Readings: r3_tiles − ft_real = tile-selection effect · r4_train − ft_real = optimizer effect · r2_team vs 0.371–0.388 = reproduction.
- **Hypothesis test (E08):** per model, strict AP, ignore-rule AP, their gap, and the number of predictions outside the annotation. Prediction: team-tile arms show far fewer outside predictions and a smaller gap, at the same recall.
- **Pre-registered rule:** recipe v2 = the arm with the highest pooled strict AP among {ft_real, r2_team, r3_tiles, r4_train}; ties within 0.005 AP go to the faster arm. It replaces ft_real only if the paired-bootstrap 95 % CI of ΔF1 vs ft_real excludes 0. Written to `recipe_v2.json` (tile and optimizer parameters) for a later finals job.
- One run per arm; training noise ≈ ±0.01 AP (Adit's 3 seeds), so treat |Δ| < 0.02 as noise even when the CI excludes 0.

## E10 Correction to E08 + decision after three independent reviews (2026-10-24 ~10:45)
- **Correction (neutral ML review, measured on DEV callus_9 and VAL callus_1 masks):** ≥ 99.5 % of the tissue is annotated. Outside the annotation there is only empty slide and debris. So the strict-metric false positives are **real errors (cells drawn on background or debris)**, not cells in unannotated tissue. The ignore-rule AP rewards them and is not the "fairer" number.
- Revised explanation of our gap to the team: our training tiles (real ≥ 90 % annotated; synthetic ≥ 80 % tissue) never show the model empty background, while the team's 512-px crops do. Job 6 tests this. "Mixing hurts because of partial annotation" is **not supported** on these samples. Callus 2, 3 and 4 still need the same coverage check.
- Other review facts:
  - Every annotated cell touches a neighbour (1,885 / 1,885 and 1,238 / 1,238), so an isolated prediction is almost surely an error: a label-free filter.
  - Medium cells (84 % of callus_1) dominate the misses. Small-cell work can add at most ~+0.006–0.009 AP.
  - Synthetic pretraining raised recall in all 3 of Adit's paired seeds (+0.010–0.015).
  - Inference settings (cellprob / flow threshold, min size) have never been tuned.
- Literature (scout): in driving sim-to-real, **self-training on unlabeled real images** gave the largest gain (DAFormer 45.6 → 58.2 mIoU). Volume matters (50k synthetic beat 3k real; 10k did not). Scattered sparse annotation beats one dense patch (SPOCO).
- Notes: research/notes/2026-10-24-1030-{neutral-ml-review,scout-sim2real-lessons,ps-gap-analysis}.md.

## E11 Results: job 6 (recipe test) + job 4 fair / ablate_a / ablate_b / lowdata  (2026-10-24, jobs 1535170 / 1534794 / 1534647 / 1534649 / 1534507, L40S; VAL 1+2 pooled, team strict AP@0.5, PolyT 3×)
**Job 6, the recipe 2×2 (pre-registered in E09):**

| run | tiles | optimizer | AP@0.5 | AP@0.75 | P strict | R | outside (cells drawn off the annotation) | recall S/M/L |
|---|---|---|---|---|---|---|---|---|
| ft_real | ours | ours | 0.341 | 0.172 | 0.579 | 0.453 | 415 | 0.15 / 0.46 / 0.71 |
| r4_train | ours | team | 0.359 | 0.177 | 0.627 | 0.457 | 325 | 0.20 / 0.46 / 0.71 |
| r2_team | team | team | 0.376 | 0.185 | 0.773 | 0.423 | 21 | 0.11 / 0.43 / 0.75 |
| **r3_tiles** | **team** | **ours** | **0.401** | **0.196** | 0.735 | 0.470 | 100 | 0.16 / 0.48 / 0.75 |

- **Recipe v2 = r3_tiles** (rule met: ΔF1 vs ft_real CI [+0.009, +0.034]). Tile effect +0.061 AP, optimizer effect +0.018 (CI includes 0), both +0.035. Reproduction: r2_team 0.376 is inside the team's 0.371–0.388.
- **Mechanism confirmed (E10):** tiles that include empty slide cut the cells drawn on background from 415 to 100 (21 with the team optimizer). "Undertrained" was a small part.
- Every synthetic set so far has the same flaw: `make_dataset` kept tiles with ≥80 % tissue, and job 3's painter trained on ≥90 %-annotated tiles only. All ft_synth / ft_mix / ft_d2 / ft_d2mix numbers are therefore "background-free" results.

**Noise floor (fair):** three identical ft_synth draws give 0.168 / 0.164 / 0.172 → differences under ~0.02 AP are noise.

**Multi-scale (fair):** real but small for fine-tuned models.
- ft_real: 3× 0.341 → ms236 0.347 (ΔF1 CI [+0.018, +0.056]). Recall S 0.15 → 0.22 and L 0.71 → 0.90, but AP@0.75 drops 0.172 → 0.159.
- stock: 0.150 → 0.177.
- ft_mix: 0.302 → 0.307. ft_d2mix: 0.321 → 0.322.

**Size fusion (E07 rule):** ft_real_ms236_fuse_d2small 0.345 vs ft_real ms236 0.347, ΔF1 CI [−0.008, +0.002] → **fails, dropped.**

**Ablations (mix mode, old recipe):** abl_full 0.302 = ft_mix. Every one-layer-off arm stays within noise:
- no_rim 0.320, no_nuclei 0.293 (CI [−0.025, +0.001], the only hint), no_clutter 0.312, no_optics 0.327, no_brightness 0.320, no_wild 0.306.
- **Reading:** no hand-built layer matters measurably. Stop tuning the hand-built painter; the learned painter is the realism lever (0.168 → 0.277).

**Lowdata (old recipe; strip = top rows of each DEV sample):**
- low10_real 0.336 and low25_real 0.354 vs ft_real (100 %) 0.341. **10 % of the annotation ≈ all of it** under the old recipe.
- Synthetic did not help at low data: low10_mix 0.306, low25_mix 0.304. The pre-registered "less annotation" rule fails.
- Needs a recheck under recipe v2 (job 7 real).

**Struck:** hand-built layer tuning, size fusion, "train longer". **Kept:** the learned painter, background in training tiles, multi-scale as an option, the annotation-savings question.

## E12 Job 7: design + pre-registered rules (written 2026-10-24 ~11:50, BEFORE any job 7 result)
Everything uses recipe v2: team crops (512 px, ≥20 % annotated, ≥3 cells, min_train_masks 1) + our optimizer (batch 8, 10 × 800). `hazel/job7.py`; two menus that can run in parallel.

- **job7_real:**
  - v2_rep: r3_tiles' crops in another order (noise floor under v2).
  - v2_low10 / v2_low25: the top 10 % / 25 % of each sample's crops (one strip). The log reports the share of annotated cells.
  - Multi-scale for r3_tiles.
- **job7_synth:**
  - painter_bg: pix2pix retrained 30 min on DEV tiles ≥20 % annotated, so it sees background.
  - size_rule.
  - synth_bg: 1,600 sections × 2 tiles; half cut at the section edge (20–80 % tissue), half ≥80 %.
  - paint_bg.
  - Arms: v2_d2bg (synthetic only), v2_d2bg_low10 (start from v2_d2bg → 10 % strip), v2_d2bg_real (start from v2_d2bg → all crops).
- **Rules:**
  - Noise floor nf = max(|v2_rep − r3_tiles|, 0.01) AP.
  - size_rule: size_mult 0.853 if job 5's ft_d2v4 beats ft_d2 by > 0.01 AP with the ΔF1 CI excluding 0; else 1.0 (also 1.0 if job 5's scores are missing at that step).
  - **"A 10 % strip is enough":** the ΔF1 CI of v2_low10 vs r3_tiles lies above −0.02 (equivalence margin).
  - **"Synthetic data helps":** ΔAP > nf AND the paired ΔF1 CI excludes 0.
    - Headline: v2_d2bg_low10 vs v2_low10.
    - Team question: v2_d2bg_real vs r3_tiles.
  - Mechanism: count of cells drawn off the annotation, v2_d2bg vs ft_d2. This is direction only, because painter minutes (30 vs 40) and the tile rule both differ.
- One run per arm; VAL picks the final configuration, which is then frozen and scored once on TEST 5, 7, 8, 11.

## E13 Job 5 outcome + job 8 design and pre-registered rules (written 2026-10-24 ~12:30, BEFORE any job 8 result)
- **Job 5 (1534798) hit the 1:55 limit before training anything.** Its size fit sliced 300 mesh sections serially (~100 min, plus ~13 min of mesh loading).
  - Kept: real DEV per-cell equivalent diameter p5/25/50/75/95 = 19.0 / 28.9 / 39.3 / 58.4 / 147.8 vs synth v3 19.2 / 30.7 / 45.9 / 76.4 / 183.9 → size_mult 0.857.
  - **Not resubmitted:** small-cell work is capped at ~+0.01 (E10), and job 7's size rule falls back to 1.0 without ft_d2v4 (as pre-registered in E12).
  - Lesson: never sample sections serially on Hazel; use `make_dataset.build` (process pool).
- **Job 8 (`hazel/job8.py`, three independent menus, recipe v2):**
  - **clean** (no training):
    - r3_tiles inference grid on SPARE 6,10 (first use): cellprob {−1, 0, 1} × flow {0.4, 0.6} × isolation-filter gap {off, 2, 5} working px. The filter (`cp.drop_isolated`) removes predicted cells with no neighbour within the gap; it removes 0 of 1,885 true cells on DEV callus_9.
    - The SPARE-best setting is applied once to VAL, at plain 3× and on the 2×3×6 merge.
  - **zero** (no human labels):
    - Teacher = stock 2×3×6 merge + filter (gap 2) on the DEV images, annotations ignored.
    - Pseudo-label crops: 256-px windows, stride 128, ≥50 % covered by pseudo cells (30 % if that gives < 16 crops), ≥3 cells. Amended at ~12:45, before any Hazel run: the Mac rehearsal showed 512-px crops at ≥50 % give ~0 crops from a stock teacher with recall ~0.2.
    - st1 (fresh) → teacher st1 at 3× → st2. Pseudo-label precision/recall vs the DEV masks is logged as a diagnostic only.
  - **less:**
    - v2_low03 = 1 top crop per DEV sample.
    - v2_scat10 = 10 % of crops at random (seed 0).
    - v2_low03_st = teacher v2_low03 pseudo-labels all DEV images, with true labels inside the annotated crop.
  - A brightness-based "tissue mask" for the crop rule was tried and dropped: it found only 40–100 % of the annotated cells depending on the sample.
- **Rules** (nf = max(|v2_rep − r3_tiles|, 0.01) from job 7):
  - **clean:** adopt the SPARE-best setting only if the VAL ΔF1 CI vs the default excludes 0.
  - **zero:** "works with zero labels" if st1 or st2 beats stock ms236 by > nf AP with the ΔF1 CI excluding 0. ft_d2 (0.277) is the fake-data bar.
  - **less:**
    - scattered beats strip if v2_scat10 − v2_low10 > nf with the CI excluding 0;
    - "3 % is enough" if the ΔF1 CI of v2_low03 vs r3_tiles lies above −0.02;
    - self-training helps if v2_low03_st − v2_low03 > nf with the CI excluding 0.
  - The final candidate (best VAL configuration) is frozen and scored once on TEST.

## E14 Teammates' updates (read 2026-10-24 ~12:55) + amendments to E12/E13 (before any job 7/8 result)
**Harsha (`origin/harsha`, HANDOFF 12:45):**
- **Two-stage beats real-only on one seed:** synthetic-only pretraining → fine-tune on the 87 real crops. cal_then_real_both 0.438 at 3× / 0.450 two-pass vs real_only_both 0.402 / 0.412 (same seed). real_only at 2× epochs scores 0.400, so extra updates don't explain the gain. Seeds 1 and 2 decide (~1:45 pm).
- Mixing synthetic into real never beat real-only (8 runs, 0.335–0.380), which matches our E06 / E11.
- Their real_only_both (team crops, batch 1) 0.402–0.406 ≈ our r3_tiles 0.401 (PolyT, team crops + batch 8). PolyT+DAPI was +0.02 over PolyT under their optimizer.
- Their best synthetic-only is 0.275–0.280 (calibrated renderer), ≈ our learned painter ft_d2 0.277. Their pix2pix is blurry with a checkerboard artifact and has never been trained on.
- **Seeding bug they found:** Cellpose reseeds NumPy each epoch with the epoch number, so nonzero seeds replayed seed 0. Properly seeded repeats vary **0.017** (real-only) to **0.035** (pretrain → real) (Adit).
  - Consequence for us: our "reordered tiles" repeats (rep_synth: 0.164 / 0.168 / 0.172) underestimate training noise.
- All 11 masks look complete (agrees with E10).

**Pratham (`origin/pratham`, EXPERIMENT_LOG 12:35):** his 0.47 is not comparable with ours.
- His VAL is callus 1, 2, 6, 10, scored on 1024-px crops with edge cells skipped, and it **ignores predictions > 25 px from a labelled cell**.
- On callus 1 and 2 his real-only scores 0.352 / 0.411 under that looser metric.
- His results confirm ours: mixing stays within noise; synthetic-only beats stock (0.291 vs 0.174); a 2×+3× merge gives +0.011 AP and small-cell recall 0.29 → 0.36.

**Amendments (written before any job 7 or job 8 result):**
- Noise floor for every job 7/8 rule: nf = max(|v2_rep − r3_tiles|, **0.02**), not 0.01. Job 7's printed RULE lines use 0.01, so re-read them with 0.02.
- New job 8 `less` arm: **v2_d2bg_low03** = Harsha's two-stage idea at 3 % annotation. It starts from job 7 synth's v2_d2bg (synthetic-only, background-aware painter), then trains on 1 crop per DEV sample. Rule: helps if v2_d2bg_low03 − v2_low03 > nf with the CI excluding 0. Its starting model comes from job 7 synth, so it runs on a re-submit after job 7 synth finishes.
- Our job 7 synth arm v2_d2bg_real is the same two-stage design with our painter, an independent replication of Harsha's 0.438.

## E15 Job 7 real (1536021, 42 min; VAL 1+2 pooled, strict AP@0.5, PolyT 3×, recipe v2)
| run | AP@0.5 | AP@0.75 | recall S/M/L | outside | FP in | P strict | R |
|---|---|---|---|---|---|---|---|
| r3_tiles (all 87 DEV crops) | 0.401 | 0.196 | 0.16 / 0.48 / 0.75 | 100 | 287 | 0.735 | 0.470 |
| v2_rep (same crops, reordered) | 0.387 | 0.193 | 0.13 / 0.47 / 0.75 | 141 | 278 | 0.714 | 0.459 |
| v2_low10 (top 10 % strip) | 0.404 | 0.169 | 0.23 / 0.53 / 0.63 | 35 | 587 | 0.653 | 0.514 |
| v2_low25 (top 25 % strip) | 0.398 | 0.185 | 0.19 / 0.51 / 0.72 | 66 | 489 | 0.671 | 0.495 |
| **r3_tiles 2×3×6 merge** | **0.415** | 0.196 | 0.23 / 0.52 / 0.90 | | | | |
| r3_tiles 2×6 merge | 0.408 | 0.195 | 0.22 / 0.50 / 0.91 | | | | |

- **Noise:** v2_rep − r3_tiles = −0.014 AP (ΔF1 CI [−0.020, +0.002]). That is within the amended nf = 0.02 (E14).
- **Annotation amounts:** v2_low10 = 9 crops (3 / 2 / 4 from callus 9 / 3 / 4) = **661 of 6,197 annotated cells (11 %)**. v2_low25 = 22 crops = 1,476 cells (24 %). Per sample, v2_low10 scores callus_1 0.445 and callus_2 0.362; v2_rep scores 0.395 / 0.380.
- **Annotation: a 10 % strip gives the same AP as all of it, for the second time** (old recipe 0.336 vs 0.341; recipe v2 0.404 vs 0.401). The pre-registered equivalence test is **not met**: ΔF1 CI [−0.041, +0.018] reaches below −0.02, so "no loss" can't be claimed at the 0.02 margin. The job prints this as "measurable loss", but the honest reading is "same point estimate, equivalence unproven".
  - The error profile shifts with less annotation: fewer cells on background (35 vs 100), more extra cells inside tissue (587 vs 287, likely split large cells), higher recall (0.514 vs 0.470), lower large-cell recall (0.63 vs 0.75) and AP@0.75 (0.169 vs 0.196).
- **Multi-scale on recipe v2: 0.401 → 0.415** (ΔF1 CI [+0.010, +0.047], better). Large-cell recall 0.75 → 0.90, small 0.16 → 0.23, AP@0.75 unchanged. **Current best VAL configuration: r3_tiles + 2×3×6 merge = 0.415.** For reference, Harsha has real_only_both two-pass 0.412 and two-stage 0.450 (seed 0, seeds 1–2 pending).

## E16 Job 8 clean (1536552, 31 min) + job 8 zero (1536553, 34 min); VAL 1+2 pooled, strict AP@0.5, PolyT 3×
**Clean (r3_tiles; tuned on SPARE 6,10):**
- SPARE grid: default 0.430, best = cellprob +1 / flow 0.4 / isolation gap 2 at 0.434. Every setting is within 0.434–0.430 except flow 0.6, which is worse on callus_6. The isolation filter gives small consistent gains on SPARE.
- VAL (applied once):

| run | AP@0.5 | AP@0.75 | outside | FP in | TP | P strict | R |
|---|---|---|---|---|---|---|---|
| r3_tiles 3× default | 0.401 | 0.196 | 100 | 287 | 1072 | 0.735 | 0.470 |
| r3_tiles 3× tuned | 0.410 | 0.200 | 36 | 279 | 1065 | 0.772 | 0.466 |
| r3_tiles 2×3×6 default | 0.415 | 0.196 | 184 | 444 | 1209 | 0.658 | 0.530 |
| **r3_tiles 2×3×6 tuned** | **0.435** | 0.202 | **62** | 433 | 1208 | 0.709 | 0.529 |

- Tuning on the merge removes 122 of 184 cells drawn off the tissue and loses 1 true cell. Per sample: callus_1 0.448 → 0.464, callus_2 0.382 → 0.404.
- The printed rule said "keep default" (ΔF1 CI [−0.002, +0.005]). **This exposed an instrument bug:** the bootstrap blocks (`evaluate.block_counts`) count only false positives ≥ 50 % on annotated tissue (`fp_pred`, the ignore rule). So **every paired CI since job 2 is a CI of ignore-rule F1, not of the strict team metric.** It is blind to changes in cells drawn on background, which is exactly what the filter removes.
  - Earlier decisions in the light of this:
    - recipe v2 (job 6): the strict gain (+0.060) is larger than the ignore-rule gain, so the decision stands.
    - multi-scale (E15): the ignore-rule CI excluded 0, but the strict gain is only +0.014 (outside 100 → 184); multi-scale alone is not proven under strict.
    - Combined with the filter, 0.401 → 0.435 strict.
  - Fix: score files will also save strict blocks (every unmatched prediction counts). The freeze step (job 9) re-scores the final candidates and decides with strict-metric CIs.

**Zero (no human labels; teacher stock 2×3×6 + isolation filter on the DEV images):**

| run | AP@0.5 | AP@0.75 | recall S/M/L | P strict | R |
|---|---|---|---|---|---|
| stock 3× | 0.150 | 0.071 | 0.02 / 0.18 / 0.44 | 0.441 | 0.184 |
| stock 2×3×6 (teacher) | 0.177 | 0.083 | 0.08 / 0.22 / 0.68 | | |
| st1 (round 1) | 0.205 | 0.102 | 0.04 / 0.23 / 0.69 | 0.522 | 0.252 |
| **st2 (round 2, 517 crops)** | **0.221** | 0.110 | 0.03 / 0.25 / 0.68 | 0.590 | 0.261 |
| ft_d2 (learned painter; its painter saw DEV annotations) | 0.277 | 0.100 | 0.22 / 0.39 / 0.60 | 0.477 | 0.397 |

- Rule met for both rounds: st2 − teacher = +0.044 AP (> nf 0.02), ΔF1 CI [+0.013, +0.086] (ignore-rule F1; the strict gain is larger because outside cells fell 212 → 199 while TP rose).
- **With zero human annotation: 0.150 → 0.221 (+47 %), still climbing at round 2.** It is precision-led (0.44 → 0.59). Small-cell recall did not improve.

## E17 Job 8 less (1536564, 44 min; VAL 1+2 pooled, strict AP@0.5, PolyT 3×, recipe v2)
| annotation | run | AP@0.5 | AP@0.75 | recall S/M/L | outside | FP in | R |
|---|---|---|---|---|---|---|---|
| 1 crop per DEV sample (3 crops, ≈ 3 %) | v2_low03 | 0.277 | 0.106 | 0.05 / 0.34 / 0.42 | 57 | 342 | 0.325 |
| same + self-training on all DEV images | v2_low03_st | 0.258 | 0.100 | 0.02 / 0.33 / 0.43 | 278 | 242 | 0.317 |
| 10 % scattered (9 random crops) | v2_scat10 | 0.394 | 0.168 | 0.14 / 0.50 / 0.70 | 95 | 409 | 0.481 |
| 10 % strip (11 % of cells, E15) | v2_low10 | 0.404 | 0.169 | 0.23 / 0.53 / 0.63 | 35 | 587 | 0.514 |
| all 87 crops | r3_tiles | 0.401 | 0.196 | 0.16 / 0.48 / 0.75 | 100 | 287 | 0.470 |

- **The annotation curve has a cliff between 3 % and 11 %:** 0.277 → 0.404, then flat to 100 %. 3 % is clearly worse (ΔF1 CI [−0.194, −0.099]).
- **Scattered vs strip: no difference** (−0.009 AP, CI [−0.027, +0.036]). The literature's "scattered is better" does not show here.
- **Self-training from the 3 % model does not help** (−0.019, CI [−0.019, +0.030]) and draws more cells on background (57 → 278). Contrast job 8 zero, where self-training from the stock 2×3×6 teacher helped (+0.044). The 3 % teacher misses most large cells (recall 0.42), so its pseudo-labels teach "large cell = background".
- Coincidence worth stating: **learned-painter fake data alone (ft_d2, 0.277) = 3 annotated crops (0.277).**
- v2_d2bg_low03 (fake pretraining → 3 %) was skipped as designed; re-submit job8_less after job 7 synth. It sits exactly at the cliff, so this is the most informative remaining arm.

## E18 Job 7 synth (1536024 + resubmit 1537857; VAL 1+2 pooled, strict AP@0.5, PolyT 3×, recipe v2) + Harsha's two-stage seeds
| run | AP@0.5 | AP@0.75 | recall S/M/L | outside | P strict | R |
|---|---|---|---|---|---|---|
| ft_d2 (old painter, ≥ 80 % tissue tiles) | 0.277 | 0.100 | 0.22 / 0.39 / 0.60 | 465 | 0.477 | 0.397 |
| v2_d2bg (background-aware painter + edge tiles, synthetic only) | 0.264 | 0.102 | 0.15 / 0.34 / 0.64 | 390 | 0.527 | 0.345 |
| v2_low10 (10 % strip) | 0.404 | 0.169 | 0.23 / 0.53 / 0.63 | 35 | 0.653 | 0.514 |
| v2_d2bg_low10 (synthetic → 10 % strip) | 0.409 | 0.166 | 0.23 / 0.53 / 0.65 | 43 | 0.659 | 0.519 |
| r3_tiles (all crops) | 0.401 | 0.196 | 0.16 / 0.48 / 0.75 | 100 | 0.735 | 0.470 |
| v2_d2bg_real (synthetic → all crops) | 0.401 | 0.203 | 0.15 / 0.47 / 0.75 | 99 | 0.743 | 0.466 |

- **Pre-registered rules: "no clear help" on both** (+0.005, CI [−0.007, +0.022]; −0.000, CI [−0.018, +0.014]). One seed each.
- The background-aware painter did not improve synthetic-only (0.264 vs 0.277, CI [−0.051, +0.007]). It draws fewer cells on background (465 → 390) but recalls fewer cells.
  - The audit says what still differs from real: fewer cells per tile (15 vs 26), bigger cells (eqd 44 vs 36) and fainter walls (edge contrast 1.13 vs 1.55–1.66).
- The painter step and mesh slicing took 30 + 47 min on Hazel (callus mesh load 11 min).
- **Harsha's two-stage, seeds 0–2 (NOTES 1:48 pm, two-pass, paired vs real_only_both same seed):** +0.038, +0.031, +0.003. Mean real_only_both 0.407 ± 0.011 vs cal_then_real_both 0.431 ± 0.016. His 11:31 am rule picks cal_then_real_both. His setup differs from ours: calibrated hand renderer, both channels, team optimizer (batch 1, 3,000 steps).
- **Team reading:** two-stage pretraining is the only way synthetic data has helped anyone. The gain is small (~+0.02 mean, 2 of 3 seeds clear), and our single painter-based replication shows 0.000.

## E19 Job 8 less re-submit (1538456): synthetic pretraining at 3 % annotation — first clear synthetic win
| run | AP@0.5 | AP@0.75 | recall S/M/L | per sample (callus 1 / 2) |
|---|---|---|---|---|
| v2_low03 (3 real crops) | 0.277 | 0.106 | 0.05 / 0.34 / 0.42 | |
| **v2_d2bg_low03 (synthetic-only v2_d2bg → the same 3 crops)** | **0.337** | 0.131 | 0.12 / 0.42 / 0.61 | 0.370 / 0.301 |
| v2_low10 (9 crops, 11 % of cells) | 0.404 | 0.169 | 0.23 / 0.53 / 0.63 | 0.445 / 0.362 |

- **Pre-registered rule met:** +0.060 AP (> nf 0.02), ΔF1 CI [+0.043, +0.102] (lenient-F1 CI; strict ignore-rule gap is small for both). One run.
- Reading: synthetic pretraining recovers about half of the drop from 11 % to 3 % annotation (0.277 → 0.337, vs 0.404). Small, medium and large recall all rise.
  - Where real data is plentiful (10 %, 100 %) it adds nothing (E18). Where real data is scarce it helps, consistent with the scout's note and Harsha's two-stage.
- Needs replication: one 3 % pick (the top crop of each sample), one run. Next: different 3 % picks × {real only, synthetic → real}.

## E20 Job 10: design + pre-registered rules (written 2026-10-24 ~15:50, BEFORE any job 10 result)
- **rep1–3** replicate E19. For each seed k, draw 1 random team crop per DEV sample (≈ 3 %) and train the pair on exactly those crops:
  - v2_r03_s{k} = real only;
  - v2_d2bg_r03_s{k} = start from v2_d2bg, then those crops.
  - **Rule:** "synthetic pretraining helps at 3 %" holds if the mean Δ over the 4 pairs (job 8's top-crop pair + seeds 1–3) is > 0.02 AP AND ≥ 3 of 4 pairs are positive. Strict CIs are reported per pair.
- **both:** r3_tiles_both = recipe v2 on PolyT+DAPI.
  - It is scored at 3× and with the best inference (2×3×6 merge, cellprob 1, flow 0.4, gap 2), next to PolyT r3_tiles re-scored identically.
  - **Rule:** adopt PolyT+DAPI for our TEST candidate only if the best-inference Δ > 0 with the strict ΔF1 CI excluding 0. It writes the card `final_candidates/samarth_v2_both`.

## E21 Job 9 verify #1 (1538991, 14 min; VAL 1+2 pooled, strict AP@0.5, strict-metric paired CIs)
| card | AP@0.5 | expected | AP@0.75 | recall S/M/L | callus 1 / 2 | outside |
|---|---|---|---|---|---|---|
| stock | 0.150 | 0.150 ✔ | 0.071 | 0.02 / 0.18 / 0.44 | 0.162 / 0.137 | 212 |
| samarth_v2 | 0.435 | 0.435 ✔ | 0.202 | 0.23 / 0.52 / 0.91 | 0.464 / 0.404 | 62 |
| adit_cpdino_real5_3scale (own script, Cellpose-DINO) | **0.459** | 0.453 ✔ | 0.227 | 0.23 / 0.56 / 0.92 | 0.492 / 0.426 | 40 |

- Adit vs samarth_v2: +0.024, strict CI [+0.000, +0.048] (borderline better).
- Harsha's card was skipped (its model was still uploading at scan time). Re-verify.
- **Earlier decisions re-checked with strict CIs:**
  - recipe v2 vs stock: +0.252, CI [+0.261, +0.353] ✔
  - 3× cleanup: +0.008, CI [+0.003, +0.019]. The lenient CI had said "no".
  - **Multi-scale merge alone: +0.014, CI [−0.005, +0.034] → not proven** (lenient had said "better").
  - Cleanup on the merge: +0.020, CI [+0.010, +0.037]. The lenient CI had said "no".
  - Merge + cleanup together: +0.033, CI [+0.016, +0.055] ✔
  - Net: the final configuration stands; the order of credit changes (the cleanup filter carries the merge).
- **Verify #2 (1539350, 2 min):** team4_cal_then_real_both_s0 (Harsha; script card following his card.txt, use_bfloat16=False, his merge code) = **0.455** (expected 0.450 ✔). Callus 1 / 2 = 0.476 / 0.433; AP@0.75 0.222; outside 24; P 0.769, R 0.527.
  - vs samarth_v2: +0.020, strict CI [+0.002, +0.039].
  - **VAL board:** Adit 0.459 ≈ Harsha 0.455 > samarth_v2 0.435 ≫ stock 0.150. All 4 cards are verified and ready for TEST. Pratham's card is pending.

## E22 Job 10 (1539423–1539426; VAL 1+2 pooled, strict AP@0.5, recipe v2)
**Synthetic pretraining at 3 % annotation REPLICATES** (pre-registered rule E20: mean Δ > 0.02 and ≥ 3 of 4 positive):

| 3 % pick (1 crop per DEV sample) | real only | synthetic (v2_d2bg) → real | Δ | strict ΔF1 CI |
|---|---|---|---|---|
| top crops (job 8) | 0.277 | 0.337 | +0.060 | n/a (scored before strict blocks) |
| random, seed 1 | 0.242 | 0.261 | +0.018 | [+0.001, +0.041] |
| random, seed 2 | 0.336 | 0.356 | +0.020 | [+0.007, +0.039] |
| random, seed 3 | 0.280 | 0.303 | +0.023 | [+0.004, +0.045] |
| **mean** | 0.284 | 0.314 | **+0.030** | 4 / 4 positive; every strict CI excludes 0 |

- Typical gain ≈ +0.02 (3 random picks), with +0.06 on the top-crop pick.
- **Which 3 % you annotate matters more than synthetic pretraining:** real-only ranges 0.242–0.336 across picks. Seed 1's crops held 176 / 5 / 4 cells, seed 2's 47 / 84 / 252.
- Synthetic pretraining adds the same ~+0.02 regardless of the pick.

**PolyT + DAPI does not help our recipe:**
- plain 3×: 0.401 → 0.410 (+0.008, CI [−0.007, +0.029]);
- best inference: 0.435 → 0.422 (−0.013, CI [−0.028, +0.010]) → keep samarth_v2 (PolyT).

Teammates saw +0.02 with batch 1 / 3,000 steps; under our recipe it does not carry over. The job still wrote a `final_candidates/samarth_v2_both` card (a code oversight: it writes the card whatever the rule says). It is **removed from the TEST set** by the rule.

## E23 Combination candidates (job 9 verify 1539691; VAL 1+2 pooled, strict AP@0.5); rule pre-registered ~19:10
| card | AP@0.5 | AP@0.75 | callus 1 / 2 | recall S/M/L | P strict | R | outside |
|---|---|---|---|---|---|---|---|
| Harsha, own two-pass (3×+6×) | 0.455 | 0.222 | 0.476 / 0.433 | 0.16 / 0.53 / 0.90 | 0.769 | 0.527 | 24 |
| Adit, cpdino 3-scale | 0.459 | 0.227 | 0.492 / 0.426 | 0.23 / 0.56 / 0.92 | 0.724 | 0.556 | 40 |
| combo_harsha3 (Harsha's model + Adit's 3-scale merge) | 0.459 | 0.213 | 0.485 / 0.433 | 0.21 / 0.57 / 0.92 | 0.712 | 0.564 | 37 |
| **combo_harsha3_tta** (+ test-time augmentation) | **0.468** | 0.223 | 0.503 / 0.432 | 0.22 / 0.56 / 0.95 | 0.735 | 0.562 | 42 |
| **combo_ens_tta** (DINO + SAM flows averaged, 3-scale, TTA) | **0.466** | **0.237** | 0.493 / 0.438 | 0.21 / 0.54 / 0.93 | **0.762** | 0.545 | 31 |

- Both TTA combos beat both teammates' cards on **both** VAL samples, but only by +0.007 to +0.009 over Adit (inside nf 0.02).
- vs samarth_v2: +0.033 / +0.031, strict CIs [+0.015, +0.048] / [+0.015, +0.047].
- The CI vs Adit was not printed: the verify ran with the previous zip. Re-run verify with the 93,911-byte zip; the cards are reused.
- The ensemble gives the best outlines (AP@0.75 0.237) and the best precision. Adding the 2× pass to Harsha's model raises small-cell recall 0.16 → 0.21–0.22.
- **Strict CIs vs Adit's card (verify 1539995):**
  - combo_harsha3_tta +0.008, CI [−0.010, +0.028];
  - combo_ens_tta +0.007, CI [−0.006, +0.020];
  - combo_harsha3 +0.000;
  - Harsha −0.004, CI [−0.025, +0.022];
  - samarth_v2 −0.024, CI [−0.048, −0.000].
- **Pre-registered rule → no combo replaces Adit's card.** The top tier (Adit, Harsha, the combos at 0.455–0.468) is statistically tied on VAL.
- Lesson: Job Composer copies the folder (zip included) at job creation, so re-submitting an old job reruns old code. Always create a New Job after uploading a new zip.

## E24 Job 11: robustness of the final candidates; design + rule (written 2026-10-24 ~20:20, BEFORE any job 11 result)
- Why: the final model is scored on an unseen dataset, and the VAL top tier (Adit, Harsha, the combos) is tied on two callus images.
- **leaf:** K = 3 windows of 6000² native px per leaf sample (leaf 1, 2; DAPI+PolyT; no candidate trained on leaf), chosen by annotation coverage before any prediction. The run logs leaf cell size and the share of isolated true cells (our filter assumes 0 %).
- **zoom:** the central 8000² of VAL callus 1 and 2, rescaled ×0.67 and ×1.5, as if taken with another pixel size.
- **Rule:**
  - top tier = the best VAL card + every card whose strict CI vs it includes 0;
  - robustness = mean(leaf ignore-rule AP, zoom ×0.67 strict AP, zoom ×1.5 strict AP). Leaf uses the ignore rule because leaf annotation completeness is unknown;
  - final pick = the top-tier card with the highest robustness.

## E25 Neutral audit of Adit's new candidates (read 2026-10-24 ~20:40 from origin/synthetic-pipeline, commits to b37ba66)
- **Claims:**
  - adit_v2 (real only, Cellpose-DINO) **0.481**;
  - adit_v3 (synthetic pretraining → same real fine-tune) **0.487**: 4 scales (3/6/4/2), plain + CLAHE inputs averaged, test-time augmentation, 2× cells ≥ 4,000 px²;
  - training order: synthetic → real 0.487 > real 0.481 > real → synthetic → real 0.479 > real → synthetic 0.414.
- **What is solid:**
  - No VAL/TEST pixels in the weights (audited: hash, init chain, weight distances).
  - Reproduced with his own predict.py on raw VAL images.
  - The training-order result is informative: *ending* on synthetic data hurts (0.414), so a domain gap remains.
- **Selection overfitting (the main risk):**
  - final_select.log lists ~40 configurations scored on the same two VAL images (thresholds, TTA, min-area 0–6,000, CLAHE, Gaussian, ensembles, 4× scale, boundary loss, pretraining).
  - The path 0.453 → 0.464 → 0.481 → 0.487 is a chain of VAL-picked steps of +0.006 to +0.017 each, all inside the noise (seeded repeats vary 0.017–0.035; pooled-VAL CIs ±0.02).
  - Taking the maximum of ~40 noisy variants inflates the winner, so expect the TEST / new-data number to come in lower, likely around 0.46–0.47 (judgement, not measured).
- **Robustness risk:** the absolute thresholds (6× cells ≥ 50,000 px², 2× cells ≥ 4,000 px²) and the CLAHE tile size are tied to callus cell size and pixel size. On data with another pixel size they may misfire. Job 11 zoom tests exactly this.
- **Synthetic contribution, by his own card:**
  - single pass +0.010 (0.441 vs 0.431; real-only seeds 0.424 / 0.428 / 0.431);
  - v1 pipeline +0.000 (0.464 vs 0.464);
  - v2 pipeline +0.006.
  - Not established at full annotation, consistent with E18.
- **Disclosed exposure:** an earlier, discarded generator calibration used VAL 1, 2 and **TEST 5, 7**, and the generator design was informed by viewing callus 1 and 6. The weights are clean, but the slides must state this. Our own TEST table stays the team's one-shot measure.
- **Same caution for us:** the combos (3 variants) and the ladder were also VAL-picked. Our cleanup was tuned on SPARE and applied to VAL once (less selection), and Harsha used a pre-registered rule over 3 seeds.
- **How to know what's real:** (1) TEST once on 5, 7, 8, 11 with frozen cards (job 9); (2) robustness on leaf and zoom (job 11); (3) strict paired CIs vs the other cards on the shared scorer (job 9 verify). Selection effects can't be removed from VAL numbers, only checked on untouched data.

## E25 Job 12: outline pictures + per-cell classes (descriptive, no decision rule; written 2026-10-24 ~21:00, before any job 12 result)
- Why: AP says *how many* cells are right, not *how* they fail. The rubric asks for segmentation overlays and failure cases, and the website needs "our model" outlines.
- No Cellpose and no training: it reads job 9 verify's saved VAL predictions (`final_preds/val/*.npz`). Every expert cell is classed good (IoU ≥ 0.75) / loose (0.5–0.75) / merged / split / missed, and every prediction good / loose / merged / split / extra on slide / extra on tissue. Also: median IoU and predicted/expert area of found cells (is the model drawing outlines systematically too small?), and the share of RNA molecules put in the right cell.
- Windows come from the expert mask only (the website's callus 1 window, plus the 2 densest and 1 tissue-edge window per VAL sample). Gallery cells are random (seed 26), not hand-picked.
- Dry run on fake predictions with known damage (callus 1): 29 planted merges → 27 classed merged; 40 planted blobs on slide → 38 extra_bg + 1 extra_tissue; shrunk outlines → area ratio 0.81 / 0.62.
- Sanity check to read in the log: "AP here" (from the 3× maps) should sit within ~0.01 of job 9's number.

## E26 Job 11 robustness: leaf 1540161 FINAL; zoom PARTIAL (the zoom job was still running, so its columns pooled only the windows done by then). The pick below is PROVISIONAL until the zoom summary
| card | VAL | leaf (ignore) | leaf strict | zoom ×0.67 | zoom ×1.5 | robustness | tier |
|---|---|---|---|---|---|---|---|
| **combo_ens_tta** | 0.466 | 0.325 | 0.325 | **0.454** | **0.484** | **0.421** | top |
| adit_cpdino_real5_3scale | 0.459 | 0.336 | 0.334 | 0.447 | 0.461 | 0.414 | top |
| combo_harsha3_tta | 0.468 | 0.316 | 0.314 | 0.441 | 0.469 | 0.409 | top |
| combo_harsha3 | 0.459 | 0.316 | 0.311 | 0.442 | 0.461 | 0.406 | top |
| samarth_v2 | 0.435 | **0.343** | **0.343** | 0.418 | 0.439 | 0.400 | — |
| team4_cal_then_real_both_s0 | 0.455 | 0.306 | 0.304 | 0.397 | 0.452 | 0.385 | top |
| stock | 0.150 | 0.248 | 0.247 | 0.137 | 0.188 | 0.191 | — |

- **Provisional** pre-registered pick: combo_ens_tta (DINO + SAM ensemble, 3-scale, TTA); recompute from the zoom job's own summary. Robustness margins are small (0.421 vs 0.414); single-window AP varies 0.16–0.45.
- **Leaf (unseen tissue):**
  - Cells are bigger than callus (median eq. diameter 136–200 vs ~115 native px). Only 1 of 2,097 true cells is isolated, so the isolation-filter assumption holds on leaf.
  - Every fine-tuned card beats stock (0.248) by +0.06 to +0.10, but drops from ~0.46 (VAL) to ~0.31–0.34: a generalization gap of ~0.13.
  - **samarth_v2 is best on leaf (0.343)**, ahead of every team card. Ignore ≈ strict, so the leaf annotation is ~complete in these windows.
- **Zoom:** Harsha's two-pass is the most scale-sensitive (×0.67 → 0.397: its fixed area threshold misfires when cells shrink). The ensemble is the most stable.
- **FINAL (zoom 1540163 complete, all 4 windows):**

| card | VAL | leaf | zoom ×0.67 | zoom ×1.5 | robustness |
|---|---|---|---|---|---|
| **adit_cpdino_real5_3scale** | 0.459 | 0.336 | 0.447 | 0.461 | **0.4147** |
| combo_ens_tta | 0.466 | 0.325 | **0.454** | **0.462** | 0.4137 |
| combo_harsha3_tta | 0.468 | 0.316 | 0.441 | 0.447 | 0.401 |
| combo_harsha3 | 0.459 | 0.316 | 0.442 | 0.431 | 0.396 |
| samarth_v2 | 0.435 | **0.343** | 0.418 | 0.418 | 0.393 |
| team4_cal_then_real_both_s0 | 0.455 | 0.306 | 0.397 | 0.435 | 0.379 |
| stock | 0.150 | 0.248 | 0.137 | 0.159 | 0.181 |

- **Rule pick: adit_cpdino_real5_3scale** (0.4147), by 0.001 over combo_ens_tta, which is a tie. These two are the robust pair.
- The VAL winner combo_harsha3_tta falls to third. Harsha's two-pass is the most scale-fragile (×0.67: 0.397).
- Every trained model keeps ~0.42–0.46 under a ×0.67 / ×1.5 rescale of callus. Stock stays at 0.14–0.16.

## E27 Job 9 verify #4 (1541781, 12 min; VAL 1+2 pooled, strict AP@0.5): Adit v3 + Pratham added
| card | AP@0.5 | expected | AP@0.75 | P / R | callus 1 / 2 | vs adit_cpdino (strict ΔF1 CI) |
|---|---|---|---|---|---|---|
| **adit_v3** (synthetic → real, Cellpose-DINO, 4-scale + CLAHE + TTA) | **0.493** | 0.487 ✔ | 0.238 | 0.772 / 0.577 | 0.520 / 0.465 | **[+0.015, +0.052] better** |
| pratham_fr_real_e100_s2 (real only, cpsam, [DAPI, PolyT], team two-pass) | 0.448 | 0.442 ✔ | 0.226 | 0.790 / 0.509 | 0.464 / 0.431 | [−0.033, +0.013] tie |
- adit_v3 is the first card clearly above adit_cpdino_real5_3scale on VAL; it beats samarth_v2 by +0.058 ([+0.031, +0.080]).
- Caution (E25): v3's inference was picked from ~40 VAL configs, so part of the +0.034 can be selection. Job 11 leaf/zoom and TEST decide.
- Pratham: highest precision of all cards (0.790), lowest recall among trained cards (0.509); ties samarth_v2 ([−0.007, +0.031]).
- Runtime on L40S: adit_v3 ~250 s per 12k sample (vs ~75 s for adit_cpdino); Pratham ~36 s.

## E28 Job 11 robustness with adit_v3 + Pratham (leaf 1541893, zoom 1541894; FINAL, both jobs complete) and HEADLINE PICK (written 2026-10-25 ~00:30, BEFORE any TEST result)
| card | VAL | leaf | zoom ×0.67 | zoom ×1.5 | robustness |
|---|---|---|---|---|---|
| **adit_v3** | **0.493** | **0.367** | 0.447 | **0.471** | **0.429** |
| combo_ens_tta | 0.466 | 0.325 | **0.454** | 0.462 | 0.414 |
| adit_cpdino_real5_3scale | 0.459 | 0.336 | 0.447 | 0.461 | 0.414 |
| combo_harsha3_tta | 0.468 | 0.316 | 0.441 | 0.447 | 0.401 |
| combo_harsha3 | 0.459 | 0.316 | 0.442 | 0.431 | 0.396 |
| samarth_v2 | 0.435 | 0.343 | 0.418 | 0.418 | 0.393 |
| pratham_fr_real_e100_s2 | 0.448 | 0.336 | 0.392 | 0.440 | 0.389 |
| team4_cal_then_real_both_s0 | 0.455 | 0.306 | 0.397 | 0.435 | 0.379 |
| stock | 0.150 | 0.248 | 0.137 | 0.159 | 0.181 |
(The leaf job's summary printed zoom 0.426 / 0.502 for adit_v3 from the zoom windows done at that moment; the zoom job's summary above is final.)
- **Rule pick (E23/E26 rule: top tier by strict CI vs the best VAL card, then highest robustness): adit_v3.** It is the only card in the top tier, and it also has the highest robustness score.
- The over-tuning worry (E25) is not borne out on held-out conditions: v3 is best on unseen leaf tissue (0.367, +0.024 over samarth_v2, previously best) and at ×1.5. At ×0.67 it ties adit_cpdino (0.447). Its absolute size thresholds did not misfire under rescaling, unlike the two-pass cards (Harsha 0.397, Pratham 0.392 at ×0.67).
- **Attribution caveat (state on slides):** adit_v3 vs adit_cpdino changes BOTH training (synthetic pretraining) and inference (4 scales, CLAHE, TTA, 2× size rule). By Adit's own matched comparison the synthetic stage adds +0.006 (full pipeline) / +0.010 (single pass). So v3's lead is mostly inference. The fake-data claim rests on E22 (3 % annotation, 4/4) and Adit's synthetic-only 0.235.
- **Pre-registered TEST reading (callus 5, 7, 8, 11; one shot, all 9 verified cards):**
  - headline = adit_v3's TEST strict AP@0.5;
  - expect lower than VAL (selection; E25 judgement 0.46–0.47);
  - claim "adit_v3 > stock" if its strict ΔF1 CI vs stock excludes 0;
  - report every card's TEST number regardless of rank; no card is re-picked after TEST.

## E29 Story note: large cells (VAL 1+2; written 2026-10-25 ~01:00, before TEST; recheck on TEST S/M/L)
- Feedback from a graduate student: the story is stronger if we can say what we specialised in.
- Expert size distribution, callus 1 (from the mask; team bins in native px²):

| bin | cells | share of tissue area | median eq. diameter |
|---|---|---|---|
| small < 5k | 128 (10 %) | 0.9 % | 69 px |
| medium | 1,039 (84 %) | 48.3 % | 139 px |
| large ≥ 100k | 73 (6 %) | 50.7 % | 573 px |

  Callus 2 (scored bins): 83 / 584 / 99.
- Recall S/M/L, stock → adit_v3: 0.02 / 0.18 / 0.44 → 0.24 / 0.58 / 0.94. Every top card has a dedicated coarse pass (6× pass, ≥ 50,000 px²) for giant cells.
- Area-weighted recall (ESTIMATE: callus-1 area shares × pooled bin recall, not measured): adit_v3 ≈ 0.77, stock ≈ 0.31.
- adit_v3 VAL counts: TP 1,318 / FP 389 (347 on tissue + 42 outside) / FN 965 of 2,283 scored expert cells.
  - found 57.7 % of expert cells (recall);
  - 77.2 % of drawn cells are real (precision);
  - AP@0.5 0.493; tight outlines (AP@0.75) 0.238.
- Slide line: "6 % of cells hold half the tissue; a dedicated pass for them takes recall from 44 % to 94 %." Small cells (24 % recall, 1 % of area) are the open problem.

## E30 Job 12 VAL with area metrics (1542726, 9 min; whole VAL 1+2; adit_v3 + Pratham included)
| card | AP | AP@.75 | tight | missed | mrg+spl | extra | RNA ok | area found | area right |
|---|---|---|---|---|---|---|---|---|---|
| adit_v3 | 0.494 | 0.236 | 33 % | 24 % | 18 % | 11 % | 64 % | **80 %** | **72 %** |
| combo_harsha3_tta | 0.469 | 0.223 | 32 % | 26 % | 18 % | 12 % | 65 % | 80 % | 72 % |
| combo_ens_tta | 0.466 | 0.238 | 33 % | 29 % | 17 % | 10 % | 62 % | 78 % | 71 % |
| adit_cpdino_real5_3scale | 0.460 | 0.227 | 33 % | 23 % | 22 % | 10 % | 65 % | 77 % | 69 % |
| pratham_fr_real_e100_s2 | 0.449 | 0.226 | 30 % | 31 % | 18 % | 9 % | 60 % | 78 % | 71 % |
| samarth_v2 | 0.434 | 0.202 | 29 % | 26 % | 21 % | 14 % | 62 % | 76 % | 68 % |
| stock | 0.149 | 0.071 | 9 % | 75 % | 6 % | 38 % | 20 % | 30 % | 24 % |
- Measured (replaces the E29 estimate of ~0.77 / ~0.31):
  - "area found" = share of expert cell area in cells found at IoU ≥ 0.5;
  - "area right" = the share of expert area that the matching outline actually covers.
- Expert cell area by size (VAL 1+2): small 1 % / medium 45 % / large 54 %.
  - adit_v3 area found by size: 28 / 64 / 94 %.
  - stock: 3 / 31 / 29 %. Stock's large-cell area found (29 %) is below its large-cell count recall (45 %), so it misses the biggest cells.
- RNA in the right cell is flat across the top cards (60–65 %). adit_v3 is 64 %, not the best (combo_harsha3 65 %). Its AP lead does not carry into RNA assignment.

## E31 TEST (callus 5, 7, 8, 11; jobs 1542926 + 1543080 on L40S; closed 2026-10-25 03:10; one shot, all 9 frozen verified cards)
| card | VAL | **TEST** | VAL→TEST | AP@0.75 | P / R | recall S/M/L | 5 / 7 / 8 / 11 |
|---|---|---|---|---|---|---|---|
| **adit_v3 (pre-registered headline)** | 0.493 | **0.470** | −0.023 | 0.228 | 0.716 / 0.578 | 0.36 / 0.54 / 0.87 | 0.440 / 0.423 / 0.331 / 0.600 |
| combo_ens_tta | 0.466 | 0.466 | 0.000 | **0.232** | 0.716 / 0.572 | 0.36 / 0.52 / 0.88 | 0.447 / 0.423 / 0.294 / 0.592 |
| adit_cpdino_real5_3scale | 0.459 | 0.455 | −0.004 | 0.213 | 0.696 / 0.567 | 0.36 / 0.53 / 0.87 | |
| combo_harsha3_tta | 0.468 | 0.451 | −0.017 | 0.214 | 0.671 / 0.578 | 0.36 / 0.53 / 0.89 | |
| pratham_fr_real_e100_s2 | 0.448 | 0.449 | +0.001 | 0.225 | 0.691 / 0.561 | 0.35 / 0.51 / 0.87 | |
| combo_harsha3 | 0.459 | 0.444 | −0.015 | 0.203 | 0.652 / 0.583 | 0.35 / 0.54 / 0.89 | |
| team4_cal_then_real_both_s0 | 0.455 | 0.442 | −0.013 | 0.212 | 0.697 / 0.546 | 0.29 / 0.50 / 0.89 | |
| samarth_v2 | 0.435 | 0.409 | −0.026 | 0.193 | 0.636 / 0.534 | 0.33 / 0.49 / 0.79 | 0.417 / 0.371 / 0.259 / 0.484 |
| stock | 0.150 | 0.173 | +0.023 | 0.076 | 0.475 / 0.214 | 0.11 / 0.20 / 0.32 | 0.134 / 0.170 / 0.079 / 0.242 |
- **Pre-registered reading (E28):**
  - headline adit_v3 TEST = **0.470**, inside the predicted 0.46–0.48;
  - adit_v3 > stock holds: strict ΔF1 CI [+0.308, +0.388] excludes 0;
  - adit_v3 > samarth_v2: [+0.039, +0.084].
- Ranking holds at the top: adit_v3 is first on TEST too, with combo_ens_tta 0.004 behind. adit_v3 vs ensemble / adit_cpdino were not CI-tested on TEST, so call them "tied top tier", not "better".
- Winner's curse visible, as predicted: the most VAL-tuned cards dropped most (adit_v3 −0.023, h3_tta −0.017, samarth_v2 −0.026). The least-tuned held (ensemble 0.000, Pratham +0.001, adit_cpdino −0.004).
- Friendly forms (adit_v3 vs stock):
  - F1 0.64 vs 0.30;
  - 2.7× strict AP;
  - precision 72 % vs 48 %;
  - recall 58 % vs 21 %.
- Sample spread: callus 11 easiest (0.60), callus 8 hardest (0.33; small and medium recall collapse, large still 0.92).
- Large-cell recall 0.87 on TEST (0.94 VAL). Small-cell recall higher on TEST (0.36 vs 0.24): TEST has more small cells in callus 5 / 11.
- Not compared: Harsha's own VM test (stock 0.212, best 0.427) used his scorer and stock two-channel setup. Our TEST table is the team's single shared ruler.

## E32 TEST area + RNA (job 12, job 1543435 on L40S, 16 min; reads the closed TEST, no model choice)
| card | TEST AP | AP@0.75 | tight / loose | merged+split | missed | extra | RNA ok | area found | area right |
|---|---|---|---|---|---|---|---|---|---|
| adit_v3 | 0.471 | 0.232 | 34 / 24 % | 19 % | 23 % | 11 % | 61 % | **77 %** | 70 % |
| combo_ens_tta | 0.466 | 0.234 | 34 / 23 % | 17 % | 26 % | 12 % | 60 % | 78 % | 70 % |
| adit_cpdino_real5_3scale | 0.456 | 0.216 | 32 / 25 % | 22 % | 21 % | 11 % | 62 % | 76 % | 69 % |
| stock | 0.173 | 0.076 | 10 / 11 % | 6 % | 72 % | 23 % | 21 % | 23 % | 19 % |
- AP here matches job 9 to ±0.001 (same masks, independent recount).
- Expert cell area by size S / M / L = 1 / 43 / 56 %. adit_v3 found by size 38 / 58 / 87 % (area 42 / 62 / 89 %); stock 13 / 21 / 31 % (area 16 / 23 / 23 %).
- RNA ok per sample, adit_v3 / stock: callus 5 68.8 / 18.4, 7 55.0 / 15.8, 8 49.1 / 12.7, 11 78.0 / 39.1 %.
- Callus 7 is a merge problem (adit_v3 330 merged vs 302 missed); callus 8 a miss problem (434 missed). Same story as E31.
- VAL → TEST the friendly metrics hold within a few points (area found 80 → 77 %, RNA 64 → 61 %). Only 4 cards drawn on TEST (pre-chosen in job12.py: stock + top 3 by VAL + adit_cpdino).
- Pictures: Hazel `runs/psi_samarth/v3/overlays` (VAL `val/`, `gallery/`; TEST `test/`, `gallery_test/`, `figs/*_test.png`). Real images: NC State only.

