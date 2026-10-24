---
name: eval-protocol
description: The fixed PSI26 evaluation protocol. Covers how real-image segmentation is scored (instance matching at IoU, AP/F1, scoring only the annotated region), the spatial train/val/test split, cell-size bins, bootstrap confidence intervals, the experiment matrix, realism metrics and the RESULTS.md log format. Load before writing eval code, reporting any number, comparing runs, or preparing the results slide.
---

# Evaluation protocol (fixed)

**Rule zero: never change this protocol to make a result look better.** If it must change (for example, organizers announce their own metric), add the new metric *alongside* the old one, log the change at the bottom of this file, and re-score earlier runs.

In plain words: for each real cell, we check whether the model drew a matching outline. A match means the two shapes overlap by more than half of their combined area. We count hits, misses and junk outlines. We count only inside the part of the image a human actually annotated, and only in a region of the image the model never trained on.

## 1. The split (decide once, before any tuning)
- **Team split (adopted 2026-10-24, `psi/splits.py` = harsha `pipeline/splits.json`, fixed before any results):** DEV 9, 3, 4 (calibration + real training tiles) · VAL 1, 2 (choose scale, checkpoints, mixing ratios) · TEST 5, 7, 8, 11 (**scored once at the very end, settings frozen; never opened before**) · SPARE 6, 10 (extra real training data).
  - Calibrate the generator on DEV (+ SPARE) only. Report VAL for every choice.
  - Caveat to state: VAL is all processing group B; TEST has no group-A (raw-intensity) sample. Spare 10 (group A) may be reported as an "other regime" check, never used for choices.
  - Mask provenance: harsha's mask QC found all 11 masks careful and none raw Cellpose output (label order not raster, cell contact 0.89–0.94), so provenance triage is not needed.
  - *Superseded:* our earlier own split (train 1,2,5,6,8,11 / val 9,3 / test 10,4,7) overlapped the team's test set and was dropped before any result on it was used.
- **Fallback (a sample on its own, e.g. the tutorial image or a leaf):** use the strip split below.
- At full resolution, take the **annotated envelope**: `envelope = binary_fill_holes(binary_closing(mask > 0, disk(25)))`.
- Cut the image into vertical (or horizontal) **strips**: train ~60% | gap | val ~15% | gap | test ~25%. Each gap is ≥ 300 px wide and is ignored. Assign each cell to the region holding its centroid; drop cells whose bounding box crosses into a gap.
- Write the split to `splits/sample_01.json` (pixel coordinates) and commit it. **Nobody looks at test-region scores until a run is final.** Tune on val.
- Strips can end up with different tissue types. Report how many cells, and the size distribution, in each region so the reader can judge.

## 2. Matching and metrics
- Downsample-and-predict at whatever scale the run uses, then **upsample the predicted masks to full resolution** (nearest neighbour). We always score at full resolution, so runs at different scales are comparable.
- IoU between every true and predicted cell from a label-overlap table (`np.bincount` over paired label IDs; don't loop over cells). At IoU > 0.5, each true cell can match at most one predicted cell, so a greedy match is exact.
- **Ignore rule (v1.0, pixel rule):** an unmatched predicted cell counts as a false positive only if **≥ 50% of its pixels lie on `mask > 0`**. Otherwise it's ignored. (The envelope rule was dropped: filling holes put unannotated cells inside the envelope, which penalized correct predictions.) This comes free from the overlap table if it keeps the true-label-0 row. Always report `n_ignored` and the ignored fraction. Drop predicted objects under 300 px in every run. Footnote sensitivity: 25% / 75% thresholds.
- Report at IoU ∈ {0.5, 0.75}:
  - **AP (Cellpose / StarDist style)** `= TP / (TP + FP + FN)`. This is what `cellpose.metrics.average_precision` computes. Say so on slides; it's not the object-detection "AP".
  - **F1** `= 2TP / (2TP + FP + FN)`, plus precision and recall.
  - Cross-check: on a small crop with no ignore rule, our numbers must equal `cellpose.metrics.average_precision`.
- **Size bins:** split the true cells into thirds (small / medium / large) by full-resolution equivalent diameter, using terciles computed from **train + val ground truth only** (never test). Add a diagnostic "huge" bin (> 400 px), and make no headline claim on it unless n ≥ 50. Fix the cut points once and write them in `splits/`. Report **recall per bin** (precision per bin uses predicted-cell size).
- Error types: **merges** (one predicted cell covering ≥ 2 true cells at > 0.3 overlap each) and **splits** (the reverse). Plant cells fail this way, and it makes a good slide.
- **Uncertainty (v1.0):** neighbouring cells are correlated, and with only 3 test samples a per-cell bootstrap overstates confidence. Use a **stratified bootstrap over 2048 px spatial blocks within each sample**, labelled "within-sample uncertainty". Compare runs with a **paired** block bootstrap on the difference. Say "better" only if the paired CI excludes 0 **and** all 3 test samples agree in sign; otherwise say *"no clear difference"*. Always show per-sample numbers next to the pooled one.
- **Secondary metrics** (in case the organizers pick something RMSE-like): per-sample cell-count error, RMSE of cell counts per 1024 px window, RMSE of log2 area on matched cells, foreground Dice.
- The full `eval.py` spec (15 functions, edge cases, 8 self-tests, row-band processing under 4 GB) is in the skeptic note, §6.

## 3. Experiment matrix (the results table)
Rows, all on the **same test region** with the same scorer:
1. Stock Cellpose, default settings, full resolution
2. Stock, tuned scale / multi-scale (the honest baseline)
3. Fine-tuned on real-train only
4. Fine-tuned on synthetic only
5. Fine-tuned on synthetic + real-train
6. Ablations of row 4 or 5: remove one generator layer at a time (nuclei, rim, per-cell variation, wall autofluorescence, blur, noise, randomization)
7. (Optional) a scaling curve: number of synthetic training images vs. F1

Channel variants (DAPI / PolyT / both) are columns, or separate small tables. Run them only if time allows.

## 4. Realism metrics (secondary; support the "would a biologist believe it" claim)
- Wall-distance profile, real vs. synthetic (see the synth-generator playbook, §4); overlay the curves.
- Wasserstein distance between the per-cell mean-intensity distributions.
- Radially averaged power spectrum, real vs. synthetic.
- **Real-vs-fake classifier test:** train a tiny classifier on tiles. Accuracy near 50% means the fakes are hard to tell apart. Report it, but don't optimize for it; usefulness beats realism.

## 5. RESULTS.md entry format
```
## R<NN> <short name>  (<date time>, commit <hash>)
- Model: cpsam | cyto3, init: stock | <path>
- Train data: <real-train / synth N=… cfg=<hash> / mix ratio>, epochs, lr
- Scale f, diameter, flow/cellprob thresholds
- Test (IoU .5): AP … [CI] · F1 … [CI] · P … · R … · recall S/M/L … / … / …
- Test (IoU .75): AP … · F1 …
- Merges/splits: … / …
- Verdict: one honest sentence. Failure cases: <file paths to overlay PNGs>
```
Log **every** run that finishes, including bad ones.

## Changes to this protocol
<!-- date — what changed — why — which runs were re-scored -->
- 2026-10-24 — **v1.1**: adopted the **team split** (above) and **team reporting**: AP@0.5/0.75 = TP/(TP+FP+FN) counting every unmatched prediction (`AP_strict`, as in cellpose/harsha) plus recall in harsha's area bins (<5k / 5k–100k / >100k native px²); our ignore-rule AP and F1 kept as extra columns. Cross-check: our stock PolyT 6× on VAL callus 1 = 0.137 / 0.090 vs harsha 0.135 / 0.089 (VAL 1+2). Re-scored: none.
- 2026-10-24 — **v1.0.1** (before any run was scored): match at IoU **≥** t (same as `cellpose.metrics`; our counts now equal it exactly on a test crop), and drop **true** objects under 300 px as well as predictions (edge-cut slivers). Implemented in `psi/evaluate.py`. Re-scored: none.
- 2026-10-23 — **v1.0 pre-registration** (before any run was scored): manual masks required for val and test; pixel ignore rule replaces the envelope rule; size bins from train+val only; block bootstrap with paired comparison and sign agreement; secondary metrics added. Why: skeptic audit ([note](../../../research/notes/2026-10-23-2000-skeptic-callus-eval-protocol.md)). Re-scored: none (no runs yet).

## Learned
<!-- /research appends verified, build-changing facts here, each with a source. -->
