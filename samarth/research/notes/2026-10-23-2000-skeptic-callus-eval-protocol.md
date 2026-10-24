# Skeptic (Protocol mode): callus evaluation protocol and eval.py spec
Phase P0-setup. Desk work only: nothing was run on the VM or the data. Every number below that is not from AGENTS.md is a proposal, not a measurement.

## Plain-language summary

1. **Split.** Hold out whole samples: 3 test, 2 val, the rest train, but test and val must be **manual** masks. We don't yet know which are manual, so the first job is to sort the 11 masks into "probably hand-drawn" and "probably Cellpose-made", then pick by a fixed recipe written down before any model is scored. The tutorial sample is the only mask we know for certain is manual, but we have all looked at it and tuned by eye on it (notebook 03), so it goes to train or val, never test. If fewer than 5 manual samples exist, a fallback table below applies.
2. **Is this mask Cellpose-made?** No single trick is reliable. Use five cheap checks on the mask file, plus one strong check (does stock Cellpose reproduce the mask almost exactly?). Calibrate every check against two known anchors: the tutorial mask (manual) and a stock-Cellpose run on a crop of that same sample (Cellpose). Treat the result as triage (clear manual / clear Cellpose / unsure), then eyeball overlays for the unsure ones. The organizers' answer overrides everything.
3. **Ignore rule.** The playbook's envelope (close, then fill holes) is wrong for this data. Filling holes means a missing, unannotated cell surrounded by annotated cells is counted as inside the annotation, so a correct prediction there becomes a false positive. Replace it with a rule on pixels: a predicted cell that matches nothing counts as a false positive only if at least 50% of its pixels sit on annotated cells (mask > 0). Otherwise it is ignored. This needs no morphology, is cheap, and reads straight off the overlap table.
4. **Bins and error bars.** Size bins: fixed cut points (terciles of equivalent diameter), computed once from train+val ground truth and frozen, plus a "huge" diagnostic bin. Error bars: with 3 test samples, bootstrapping cells makes error bars far too narrow, because neighbouring cells are correlated. Bootstrap **spatial blocks** (2048 px squares) within each sample instead. Compare two runs with a **paired** block bootstrap on the difference. Always show the 3 per-sample numbers next to the pooled one. Only claim "better" if the paired CI excludes 0 and all 3 samples agree in sign.
5. **If organizers pick an RMSE-like metric.** Pre-compute: cell-count error per sample (signed and absolute), RMSE of cell counts per 1024 px window, RMSE of log-area of matched cells, and foreground Dice. Optional extra tied to the real use: do transcripts land in the same cell as in the ground truth?

---

## 1. The split

### Why 6/2/3 stays the default
It follows the playbook and AGENTS Trap 4. Fine-tuning needs enough train samples to be worth anything, and 3 test samples is the minimum that gives a "consistent across samples" statement. Leave-one-sample-out cross-validation would be better statistically but costs 11 fine-tunes per row of the table, which we can't afford on a shared T4.

### Recipe (all inputs are masks and organizer answers, no model scores)
1. Compute per-sample mask descriptors: number of cells, median equivalent diameter, max label, log-area spread, coverage proxy (labelled fraction inside a loosely closed hull, `binary_closing(mask>0, disk(150))` then fill holes, at 1/8 scale).
2. Compute the `manual_score` (section 2). Add the organizer answer when we get it. The tutorial counts as manual with certainty.
3. **Eligible for test**: manual (confirmed, or score >= 4 of 6 and passing a human look at 3 overlay crops), not the tutorial sample, coverage proxy >= 0.6.
4. **Test** = 3 eligible samples, one from each tercile of per-sample median diameter (so small-, medium- and large-cell tissue are all represented). Ties broken by `random.Random(26)`. If fewer than 3 terciles are populated, take the 3 spread by median diameter.
5. **Val** = 2 of the remaining manual samples (the tutorial is a good candidate), else the next best.
6. **Train** = everything left, including Cellpose-made masks, but those are flagged. Row 3 of the results table (real-train) is trained on manual train samples only. Add a separate row "real-train incl. Cellpose-made" if time allows. Otherwise we would teach Cellpose its own mistakes and call it real data.
7. Freeze in `splits/callus.json` and commit before any model is scored.

### Fallback by number of manual samples M (tutorial included)
| M | Test | Val | Note |
|---|---|---|---|
| >= 7 | 3 manual | 2 manual | default |
| 5-6 | 3 manual | 2 manual (tutorial one of them) | train is mostly Cellpose-made masks; say so |
| 4 | 3 manual | 1 manual | scale tuning on one sample; report its spread |
| 3 | 2 manual | 1 manual | 2 test samples: per-sample numbers only, no sample-level claims |
| 1-2 | right-hand strips of the manual samples (playbook strip split, gap >= 300 px) | left of those, or tutorial val strip | headline claim reduced to "within sample" |
| 0 | all samples scored | none | report only agreement with Cellpose-made masks, declare circularity on the first slide |

### Extra leakage risks the playbook doesn't mention
- **Serial sections.** If the 11 samples are neighbouring slices of the same callus, a test sample may look almost like a train sample. Ask the organizers and look at thumbnails. This is a blind spot in any sample-level split, and it is not fixable for the benchmark, only reportable.
- **Tuning on the tutorial image.** Already seen by eye. Keep it out of test.
- **Cut points and heuristics must not use test ground truth.** See section 4.

---

## 2. Detecting Cellpose-made vs manual masks, from the mask alone

Think of it like asking "does this handwriting look typed?". Each check below is weak on its own. The point is to get a score and then look at pictures.

All of these should be computed on the full-resolution mask and calibrated by running the same script on (a) the tutorial mask (manual, known) and (b) a stock Cellpose output on a 3000 x 3000 crop of that tutorial sample (Cellpose, known). The thresholds below are initial guesses that the calibration should replace. Where I say "expect", it is a guess, not a measurement.

| # | Check | How (cheap) | Expect for Cellpose | Expect for manual | Trust |
|---|---|---|---|---|---|
| 1 | **Resolution fingerprint** | For k in 2..10: downsample mask by k (nearest), upsample by k (nearest), fraction of pixels unchanged | ~1.0 for some k if the mask was made at low resolution and blown up; otherwise no signal | rarely > 0.98 by chance at any k | High when it fires (nearly proof), useless when it doesn't. Current Cellpose resizes flows, so full-res output isn't blocky |
| 2 | **Size spread** | std of log(area); count of cells with eq. diameter > 500 px; max area | narrower spread; very few giants (a single working diameter fails on huge cells) | wide, as tutorial: 2 orders of magnitude, max ~1,600 px | Medium. Compare with the tutorial. Cellpose is run at several scales by some users, which fakes giants |
| 3 | **Polygon fingerprint** | per cell, `cv2.approxPolyDP` at epsilon 2 px; vertices per 100 px perimeter; length of the longest straight run; fraction of axis-aligned straight boundary edges > 30 px | many small wiggles, few long straight runs | hand polygons: few vertices, long straight segments at arbitrary angles | Medium-low. A smoothed Cellpose result or a spline-tool manual mask can fool it. Do per-sample medians, not per-cell |
| 4 | **Label bookkeeping** | `max(label) == n_unique`? Spearman correlation of label ID with centroid y and with centroid x; are IDs ordered in blocks (tiles)? | contiguous IDs; ordering follows the raster of the seeds or the tile order | gaps in IDs (cells deleted during editing), or IDs in drawing order (no spatial structure) | Low-medium. I'm not certain how Cellpose 4 orders labels. Learn it from the calibration crop, not from my memory. A "manual" mask re-exported through `relabel_sequential` would look contiguous |
| 5 | **Tile seams** | histogram of x (and y) positions of long straight vertical (horizontal) boundaries between two labelled cells; look for repeated positions at a fixed spacing | peaks at tile boundaries if run in chunks and stitched | none | High when present, absent otherwise |
| 6 | **Agreement probe (strongest)** | run stock cpsam with the best tuned scale on the sample (inference only), compute F1 and the median boundary distance vs the mask | per-cell best IoU piled up above 0.85; F1@0.5 far above the tutorial's value | like the tutorial: low-ish and spread out | Highest, but needs GPU minutes, and a Cellpose mask that was later hand-corrected, or made with another Cellpose version/diameter, will look "in between" |

`manual_score` = number of checks (1-5) pointing to manual, counting 6 as double. Anything 4 or higher out of 6 is "likely manual", 2 or lower is "likely Cellpose", the rest is "unsure, look at overlays".

**How much to trust it:** good for the two extremes, poor for the middle. The honest hard case is a mask that is Cellpose output **corrected by hand**, which the README's "sometimes Cellpose outputs, sometimes painstaking manual" doesn't rule out. For that case the circularity is partial, not binary. Mitigation: (a) get the organizers' answer (open question 2 in AGENTS), (b) report per-test-sample numbers, and (c) circularity sanity check: stock-Cellpose F1 on each test sample should not be anomalously high compared with the tutorial's stock F1. If it is, flag that sample on the slide.

---

## 3. Ignore rule, adapted to "mostly covers the sample"

### The problem with the playbook rule
`envelope = fill_holes(close(mask>0, disk(25)))`. An unannotated cell in the middle of annotated tissue is a hole, so `fill_holes` marks it inside the envelope. A correct prediction there is counted as a false positive. In dense callus tissue with partial annotation, that happens at many sites, and it penalizes exactly the better model. The disk of 25 px is also small compared with a 114 px median cell, so it does not bridge missing cells in either direction. It is only meaningful at the sample outline.

### Replacement (pixel-based)
For each predicted cell `p` that does not match any true cell at the IoU threshold:
- `fg_frac(p) = (pixels of p lying on mask > 0) / area(p)`
- if `fg_frac(p) >= 0.5`: false positive
- else: ignored (counted separately as `n_ignored`)

This is a by-product of the overlap table if the table includes true-label 0 (background/unannotated) as a row: `fg_frac = 1 - overlap(0, p)/area(p)`. No extra pass is needed.

What this does and doesn't catch:
- Splits and merges are still penalized (the fragments lie on annotated cells).
- Hallucinated cells in real gaps between annotated cells are not penalized (they are ignored). That is lenient for **every** run equally; but a run that outputs lots of extra objects in gaps gets a free pass. So **always report `n_ignored` and the ignored fraction per run**, and flag a run whose ignored fraction is more than 2x the stock run.
- Sensitivity set (run once on the baselines, report in a footnote): threshold 25% / 50% / 75%; a strict variant that counts all unmatched predictions inside a coarse hull (close disk(150) + fill holes); and a "complete windows only" variant, which scores only 2048 px windows where the labelled fraction of tissue is >= 0.8 (tissue from smoothed PolyT above the camera offset + 3 sigma). Conclusions that survive all four are safe. Conclusions that flip are "weak".
- For the strip fallback (a single sample), the envelope remains only to define where the strip is. It no longer decides FP vs ignored.

**Ground-truth side:** every labelled cell is in the denominator (FN counted) whether or not it is large, except cells whose bounding box touches a gap in the strip fallback.

**Fixed prediction clean-up (same for all runs):** drop predicted objects smaller than 300 full-res pixels (about half the smallest manual cell, 594 px). This stops a run from being ranked by how much debris it leaves in.

---

## 4. Size bins and bootstrap

### Size bins
- **Primary: fixed terciles of equivalent diameter `sqrt(4*area/pi)` on full-res ground truth**, pooled over **train + val manual samples only** (the playbook says "whole annotated set", which includes test cells; that leaks nothing about a model, but needlessly mixes in test labels. Cleaner and no harm). Write the two cut points into `splits/callus.json`. From the tutorial alone (median ~114 px) I'd guess the cuts land near 85 and 150 px, but that is a guess.
- **Why not absolute pixels:** the sizes span two orders of magnitude and terciles guarantee ~1/3 of the cells in each bin, which keeps the CIs tight. The disadvantage is that terciles are specific to this dataset. So also:
- **Diagnostic bin "huge" = equivalent diameter > 400 px** (above Cellpose's trained range times a working scale f ~ 3.5; cuts are from the Cellpose docs: 7.5-120 px). Expect < 3% of cells, a few dozen across the test set. Report counts. Do not put it in the headline, and do not claim anything about it unless n >= 50.
- Recall per bin uses the true cell's size. Precision per bin uses the predicted cell's size with the same cut points. A merged prediction is large, so merges show up as precision-bin shifts and recall loss in small/medium. That is intended.

### Bootstrap
- Resample **spatial blocks**, not cells and not samples. Block = 2048 x 2048 px at full res, 36 blocks per sample (108 for 3 test samples). Each GT cell goes to the block of its centroid; each predicted cell to the block of its centroid; each matched pair belongs to the GT cell's block. Compute (TP, FP, FN, ignored) per block once, then resampling is a sum of count arrays: 1,000 resamples cost nothing.
- **Stratified**: resample blocks within each sample, so each sample keeps its weight. Do not resample whole samples (3 samples gives 10 distinct bootstrap sets, so that CI is meaningless).
- A block of 2048 px is about 18 median cells wide, so giant cells straddle blocks; call the CI "within-sample uncertainty". It does **not** include between-sample variability, which dominates when only 3 test samples exist. State this on the slide.
- **Comparing two runs**: paired block bootstrap on the difference in F1 (same resample indices for both runs, same GT, same blocks). Verdict rule: "better" only if the paired 95% CI excludes 0 **and** the sign agrees in all 3 test samples; otherwise "no clear difference". Sensitivity: repeat with 3072 px blocks.
- **Headline = pooled (micro) metric** over the 3 test samples; also show macro (mean of per-sample F1) and the three per-sample values and their min/max.

---

## 5. Secondary metrics in case the organizers say "RMSE"
(All computed from the same stored per-cell tables, so they cost nothing extra.)
1. **Cell-count error per sample:** `N_pred_in_scope - N_gt`, relative `(N_pred - N_gt)/N_gt`, and MAE over test samples. In scope = predicted cells not ignored (so unannotated cells don't count against us). With 3 samples, RMSE across samples is meaningless statistically, so also:
2. **RMSE of cell counts per 1024 px window** (about 100+ windows per sample), versus ground truth counted in the same windows by centroid. This is the likely meaning of an RMSE on "number of cells".
3. **RMSE of log2 area on matched cells** (IoU > 0.5), plus the median signed log-ratio (tells over- vs under-size). Plain-area RMSE is dominated by a handful of 2M px cells, so don't use it except to mention why.
4. **Foreground Dice / IoU** of `pred > 0` vs `mask > 0` inside the hull (semantic coverage). Cheap, and it reports whether the model finds the tissue at all.
5. **Optional, once the coordinate grid is confirmed (AGENTS Q3):** transcript-assignment agreement. For each MERSCOPE transcript (x, y) inside annotated cells, look up its true label and predicted label; report the fraction of transcripts in a predicted cell that has a matched true cell and falls in it (precision-style), and adjusted Rand index over those transcripts. This is the actual downstream purpose (assigning RNA to cells), and speaks to the "uses transcripts" rubric line. It is a low-priority extra.

---

## 6. `eval.py` spec (implementable in ~2 h)

Dependencies: numpy, scipy, tifffile, pandas, scikit-image (needs own venv on the VM; Cellpose env lacks it), cellpose only in the test.
Memory budget: one 12000 x 12000 int32 label image is 576 MB; hold GT + pred at once (1.2 GB), plus per-band temporaries. Everything big runs in horizontal bands of 1024 or 2048 rows. No Python loops over cells or pixels.

### Files and schema
`splits/callus.json`:
```
{ "version": 1, "seed": 26, "created": "...",
  "samples": {"callus_3": {"role": "test", "provenance": "manual|cellpose|unsure", "manual_score": 5, "source": "organizer|heuristic"}, ...},
  "size_bins_eqdiam_px": [c1, c2], "huge_px": 400,
  "scorer": {"iou_thr": [0.5, 0.75], "fg_frac": 0.5, "min_pred_area": 300, "block": 2048, "B": 1000, "boot_seed": 0}}
```
Predictions: one label TIFF per sample, `<sample>_pred.tif` (any integer dtype, any scale, same aspect ratio as the GT), in `runs/R<NN>/`.

### Functions
1. `load_labels(path) -> np.ndarray[int64 or int32]`: tifffile; squeeze; assert 2D; assert dtype integer; raise on negative labels. Warn if labels > 2**31 - 1. Pred dtype can be uint16; avoid overflow by casting to int64 for key building.
2. `cell_table(lbl, f_to_full=(1.0, 1.0)) -> DataFrame[label, area, cy, cx, y0, y1, x0, x1, eqdiam, ecc]`
   - Uses `np.bincount` for area and sums of y/x per band; `scipy.ndimage.find_objects` for bboxes (labels up to max; fine for ~2k cells; if max label is huge, relabel sequentially first and keep a map). Ecc only needed for GT diagnostics (`regionprops` on GT only, or skip).
   - Areas, centroids in full-res px. For a scaled prediction, the area in full-res px must come from the upsampled labels (not area x f^2), since nearest upsampling is slightly uneven. So compute `cell_table` on the **upsampled-in-bands** stream: see 3.
3. `overlap_table(gt, pred, band_rows=1024) -> DataFrame[g, p, n]`
   - Full-res coordinates. If `pred.shape != gt.shape`, compute per-band row indices `ys = min(floor((arange(y0,y1)+0.5) * Hp/Hg), Hp-1)` and the same for columns, take `pred[np.ix_(ys, xs)]` (nearest-neighbour). Require `abs(Hp/Hg - Wp/Wg) < 1e-3 * ...` or an error "aspect ratio mismatch". This one function is the only place where scale is handled; log the effective scale in the output.
   - Per band: `key = g.astype(int64) * (Pmax + 1) + p`, `np.unique(key, return_counts=True)`; concatenate across bands, then `groupby(key).sum()`. **Includes g = 0 and p = 0** rows. This yields areas for free: `area_g = sum_p n(g,p)`, `area_p = sum_g n(g,p)`; use these as the authoritative full-res areas and centroids (also accumulate sum_y, sum_x per label with `bincount` weights per band, for GT and pred separately).
4. `match(ov, area_g, area_p, thr) -> DataFrame[g, p, iou]`: `iou = n / (area_g + area_p - n)` for rows with g>0, p>0; keep `iou > thr` (strict). With strict inequality each g and p appear at most once, so no assignment solver is needed (proof: if two disjoint predictions p1, p2 each had IoU > 0.5 with g then each covers more than half of g, impossible; holds for 0.75 too). Assert uniqueness in code and raise if violated.
5. `classify_pred(ov, area_p, matches, fg_frac=0.5, min_area=300) -> Series status in {TP, FP, IGN, TINY}`: TINY (area < min_area) is removed before everything else, including before matching (so tiny preds can't steal a match; but with strict IoU > thr they could only match tiny GT, which don't exist). `fg_frac_p = 1 - n(0,p)/area_p`. Unmatched and `fg_frac_p >= fg_frac` -> FP, else IGN.
6. `counts(status, matched_gt) -> dict`: TP, FP, FN (= unmatched GT cells), ignored, precision `TP/(TP+FP)`, recall `TP/(TP+FN)`, F1 `2TP/(2TP+FP+FN)`, AP_cellpose `TP/(TP+FP+FN)`. State in the output that AP is Cellpose-style, not detection-AP. Handle zero denominators -> NaN, and never silently 0. (Empty GT: recall NaN. Empty pred: precision NaN, recall 0, F1 0.)
7. `error_types(ov, area_g, area_p, status) -> dict`: merges and splits, symmetrical definitions:
   - **merge**: predicted cell p (not IGN, not TINY) with >= 2 GT cells g such that `n(g,p)/area_g > 0.3`. Report number of merged predictions and number of GT cells involved.
   - **split**: GT cell g with >= 2 predicted cells p (not IGN/TINY) such that `n(g,p)/area_p > 0.3`. Report number of split GT cells and number of fragments.
   - Note in the code: a cell can be both TP (IoU > 0.5) and part of a split/merge. Report separately; don't subtract.
8. `size_bin(eqdiam, cuts, huge) -> {small, medium, large}` + boolean `huge`. Per-bin recall: from GT cell table + matched flag; per-bin precision: from predicted table (TP vs FP, by predicted eqdiam; IGN excluded).
9. `block_ids(cy, cx, sample, block=2048)` -> integer block label. `block_counts(...) -> DataFrame[sample, block, tp, fp, fn, ign, tp_bin_s/m/l, gt_bin_s/m/l...]` stored per IoU threshold.
10. `bootstrap(block_counts, B=1000, seed=0, stratify='sample') -> dict of CI for F1, AP, P, R (percentile 2.5/97.5)`. `paired_delta(bc_a, bc_b, B, seed)` raises if the block tables don't have the same index (guarantees the same GT). The resample is `rng.integers(0, nblocks_in_sample, size=(B, nblocks_in_sample))` per sample, same indices for runs A and B.
11. `score_sample(gt_path, pred_path, split_cfg, region=None) -> dict + cell tables saved as parquet`. `region = (y0, y1, x0, x1)` is for the strip fallback only: pixels outside are zeroed on both sides for the overlap table, cells are kept only if their GT/pred centroid lies inside and (strip mode only) their bbox doesn't cross a gap.
12. `score_run(run_dir, split_json, role='test') -> metrics.json`:
    - per-sample: all of the above; pooled (micro) and macro numbers; bootstrap CI for the pooled; per-bin recall/precision; merges/splits; `n_ignored`, ignored fraction.
    - secondary metrics (section 5, items 1-4).
    - metadata: scorer version string, split-file SHA, git commit, effective scale per sample, cut points, parameters, date.
13. `sensitivity(run_dir, ...)`: re-score with `fg_frac` in {0.25, 0.75}, the strict hull rule, and the complete-windows filter; writes `metrics_sensitivity.json`. Run only on the baselines at first.
14. `overlay_failures(...)` (optional, 20 min): saves PNG crops of the worst 6 blocks by F1, plus 3 merges and 3 splits, for the failure-case slide.
15. CLI: `python eval.py score --split splits/callus.json --role test|val --run runs/R05 [--sensitivity]`, `python eval.py compare --a runs/R03 --b runs/R05` (paired delta + verdict rule: CI excludes 0 and all samples same sign, else "no clear difference"), `python eval.py selftest`.
    - **Test-role guard:** `--role test` requires the flag `--final` or writes into `runs/<R>/test_locked/` with a banner; default is `--role val`. This enforces "nobody looks at test scores until a run is final" by habit, not security.

### Edge cases the implementer must handle
- GT labels non-contiguous, max label >> count (relabel through the overlap table, never index arrays by raw label without a size check).
- Prediction has more than 65,535 labels (use int64 for keys).
- Prediction empty, or GT empty in a window or block (bootstrap block with zero cells: allowed, contributes zero).
- GT labels that are disconnected or hole-ridden: score as given, do not "fix" them. Log the count of GT labels with > 1 connected component (diagnostic only).
- Prediction shape differs by a rounding pixel (e.g. 3000 vs 12000/4 = 3000, but 3637 vs 12000/3.3): derive scale from the shape ratio, check horizontal and vertical agree to 0.5%, else error.
- Border-cut cells: included (same for all runs).
- GT cells smaller than `min_pred_area`: still FN if missed (they are annotation; don't hide them).
- Never use float32 for the overlap keys or areas (areas up to 2M px; fine for float64/int64 only).
- Same dtype and orientation (tifffile order, (rows, cols)); assert prediction not transposed by checking aspect ratio.
- Idempotent output: writing `metrics.json` twice with the same inputs yields identical bytes (sort keys, fixed seed).

### Self-tests (`eval.py selftest`, must pass before the first real score)
1. pred == GT -> F1 = AP = 1, no merges/splits, FP = 0.
2. pred = GT shifted by 3 px on a 100 px cell -> TP at 0.5, FN at 0.75 (compute the expected IoU by hand).
3. Merge: two adjacent GT cells covered by one big pred -> 1 merge, 0 TP (or 1 TP if IoU > thr), 2 GT involved.
4. Split: one GT cell with 2 halves -> 1 split.
5. Pred in an unannotated area -> IGN; pred half on annotated cells (fg_frac 0.5) -> FP; just under -> IGN. Boundary test of `>= 0.5`.
6. Scaled pred: GT upsampled-nearest from a downsampled copy at f = 3.3 -> F1 close to 1 and no crash on the non-integer scale.
7. **Cross-check vs Cellpose:** on a 1024 px crop with `fg_frac` set to 0 (every unmatched pred is FP), `AP@0.5` and `AP@0.75` must equal `cellpose.metrics.average_precision` to 1e-9. Known difference: Cellpose uses an assignment solver and, as far as I remember, `>=` rather than `>`; they agree unless an IoU is exactly equal to the threshold. Check the source on the VM and write the answer in the docstring. (I did not verify this; do it once.)
8. Memory/time: full 12000 x 12000 pair scored in < 2 min and < 4 GB RSS on `hack04` with `nice`.

---

## 7. Claims audit of the existing protocol (verdicts)
| Claim in playbook | Verdict | Fix |
|---|---|---|
| Greedy match is exact at IoU > 0.5 | **holds** (proof above, also 0.75) | assert uniqueness in code |
| Envelope = fill_holes(close(mask>0, disk(25))) is the ignore region | **wrong for callus** (fills unannotated cells) | pixel foreground rule |
| Cut points from terciles of the whole annotated set | **weak** (includes test labels; harmless but unnecessary) | use train+val |
| Bootstrap over test cells | **wrong at 3 samples** (cells within a sample are correlated; CIs too narrow) | stratified block bootstrap + paired deltas + sign agreement |
| Test samples must be manual | **holds** but unenforced | provenance triage + fallback table |
| Merge/split definitions ("> 0.3 overlap each") | **weak** (overlap relative to which area?) | explicit, symmetrical definitions above |

Points at stake: the ignore-rule fix and the bootstrap fix protect the Rigor line (honest reporting, CI). The provenance triage protects against a hole a plant-biology judge or an imaging judge would find in the first question ("is your test set Cellpose-made?").

---

## 8. Proposed diff to `.claude/skills/eval-protocol/SKILL.md`
No scoring has been run yet, so this is a pre-registration, not a post-hoc change. Log it under "Changes to this protocol" as v1.0.

```diff
@@ ## 1. The split
-- **Default (callus, 11 samples):** split by **whole sample**: ~6 train / 2 val / 3 test. Test samples must have **manual** masks (ask the organizers which ones are manual; Cellpose-made masks are circular for scoring Cellpose). Write the assignment to `splits/callus.json` and commit it.
+- **Default (callus, 11 samples):** split by **whole sample**: ~6 train / 2 val / 3 test. Test AND val samples must have **manual** masks (organizers' answer first; otherwise the `manual_score` triage in the skeptic note 2026-10-23-2000, plus a human look at overlays). The tutorial sample is never test (already tuned on by eye). Test = one sample from each tercile of per-sample median cell diameter, ties by `random.Random(26)`. If fewer than 7 manual samples exist, use the fallback table in that note (e.g. 3 test / 1 val at M=4; strip split at M<=2). Row 3 (real-train) uses manual train samples only. Write assignment, provenance, cut points and scorer parameters to `splits/callus.json` and commit it before any model is scored.
@@
-- At full resolution, take the **annotated envelope**: ...
+- The envelope (`close` + `fill_holes`) is used ONLY to define strip regions in the single-sample fallback. It no longer decides what is a false positive.
@@ ## 2. Matching and metrics
-- **Ignore rule (because of unannotated cells):** an unmatched predicted cell counts as a false positive only if >= 50% of its area lies inside `envelope ∩ region`. Otherwise it's ignored.
+- **Ignore rule (because of unannotated cells):** an unmatched predicted cell counts as a false positive only if >= 50% of its pixels lie on annotated cells (`mask > 0`). Otherwise it is ignored. Predicted objects < 300 full-res px are dropped for all runs. Always report `n_ignored` and the ignored fraction; footnote sensitivity at 25% / 75%, a strict hull rule, and a complete-windows-only rule (baselines only).
+- IoU strict `>` threshold, so each cell has at most one match (greedy = exact); the code asserts it.
@@ size bins
-- **Size bins:** split the true cells into thirds ... using the terciles of the whole annotated set. Fix the cut points once and write them in `splits/`.
+- **Size bins:** terciles of full-res equivalent diameter, computed from train+val ground truth only, frozen in `splits/callus.json`. Add a diagnostic "huge" bin (> 400 px); report counts, no headline claim unless n >= 50.
@@ error types
-- Error types: **merges** (one predicted cell covering >= 2 true cells at > 0.3 overlap each) and **splits** (the reverse).
+- Error types: **merge** = predicted cell with >= 2 true cells each having > 30% of their area inside it; **split** = true cell with >= 2 predicted cells each having > 30% of their own area inside it. Not mutually exclusive with TP.
@@ Uncertainty
-- **Uncertainty:** bootstrap over test cells (1,000 resamples) for 95% CIs on F1 and AP. ...
+- **Uncertainty:** stratified bootstrap over 2048 px spatial blocks within each test sample (1,000 resamples) for 95% CIs on pooled F1 and AP; label it "within-sample uncertainty". Always list per-sample values. Compare two runs with a paired block bootstrap on the difference. Say "better" only if the paired 95% CI excludes 0 AND all test samples agree in sign; otherwise "no clear difference".
+- **Secondary metrics (in case the official metric is RMSE-like):** cell-count error per sample, RMSE of per-window (1024 px) cell counts, RMSE of log2 area on matched cells, foreground Dice; optional transcript-assignment agreement.
@@ Changes to this protocol
+2026-10-23 v1.0 pre-registration: pixel ignore rule, block bootstrap, bins from train+val, manual-only val/test, secondary metrics. No runs scored yet; none re-scored.
```

---

## 9. What the judges will ask, with honest answers
1. *"Is your test set made by Cellpose?"* Answer with the organizers' reply if any; otherwise the triage table, the agreement probe, and "we also report per-sample numbers and flag any sample whose stock-Cellpose F1 looks suspiciously high".
2. *"You have 3 test samples; how sure are you?"* Within-sample CI from blocks, per-sample values, and the 3-of-3 sign rule. Between-sample variability is bigger than the CI; we say so.
3. *"What does AP mean here?"* `TP/(TP+FP+FN)` at IoU 0.5 (Cellpose/StarDist style), not the detection-AP; F1 is shown beside it.

## 10. Open items (not mine to settle)
- The organizers' metric and which masks are manual are still the largest unknowns.
- I did not verify (a) `cellpose.metrics.average_precision` internals (`>=` vs `>`, assignment solver) and (b) how Cellpose 4 orders its labels. Both are 5-minute checks on the VM and are folded into the self-test and calibration cards.
