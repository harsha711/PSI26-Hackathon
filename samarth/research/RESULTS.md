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
