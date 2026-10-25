# Results: the numbers that carry the story

Every number here is on one shared scorer unless marked, and each has a source. **E-numbers** point to
[`evaluation/EXPERIMENT_LOG.md`](evaluation/EXPERIMENT_LOG.md), the full record of the shared scorer (E01–E32).
"Chronology log" means the run-by-run VAL table in `NOTES.md` on branch `harsha`. That scorer gives stock exactly 0.150
on VAL, the same as the shared one, so the two line up. Charts: [`figures/`](figures/), made by
`figures/make_story_figs.py`.

**Split, fixed on day 1:**
- **Training:** callus 9, 3, 4 (+ 6, 10 for some models).
- **VAL:** callus 1, 2. Every choice was made here.
- **TEST:** callus 5, 7, 8, 11, scored once after the pick was written down.

---

## 0. How we score, and why our numbers look low

**AP@0.5 = TP / (TP + FP + FN).** A predicted cell counts as right (TP) only if it overlaps an expert cell by at least
half (IoU ≥ 0.5). Every extra cell (FP) and every missed cell (FN) goes into the bottom of the fraction. We score whole
12,000 × 12,000 samples at full resolution, so every one of ~2,300 cells per sample counts. That is stricter than F1:
F1 = 2·AP / (1 + AP), so **AP 0.470 is F1 0.64**.

Change the protocol and the same predictions score very differently (Wallflower on VAL, `pipeline/training_runs/scripts/protocol_check.py`):

| protocol, same predictions | AP@0.5 |
|---|---|
| whole samples, native resolution, all cells (**ours**) | **0.487** |
| masks downsampled 3× | 0.484 |
| small cells ignored | 0.526 |
| mean over 512 px tiles | 0.511 |
| easiest 25 % of tiles only | 0.727 |

So an "0.8" from another team is not comparable unless the formula, the stain, the region scored and the held-out
images all match.

## 1. Why stock Cellpose scores only 0.150 (VAL) / 0.173 (TEST)

![why stock fails](figures/story_1_why_stock_fails.png)

- **It misses cells, it doesn't invent them.** Stock finds only ~18 % of cells, but most of the cells it does draw are
  real (precision 0.45–0.78).
- **The stain hides the borders.** PolyT lights up the RNA in the cytoplasm, not the cell wall, so neighbours blend.
  Big dark vacuoles make one cell look like a ring or several patches.
- **Cell sizes span ~100×** (about 1,000 to over 100,000 px²). Stock Cellpose expects cells ~30 px across, so no single
  zoom works. Zoomed in (3×) it finds 45 % of big cells; zoomed out (6×) 64 %, but small cells drop to 1 % (chronology log).
- **This task is hard for everyone.** The same stock Cellpose scores 0.58 on another team's task and 0.150 on ours:
  about 4× harder before any training (`pipeline/RESULTS.md`).

| stock run (VAL) | AP@0.5 | cells found small / medium / large |
|---|---|---|
| PolyT, 3× | **0.150** | 2 / 18 / 45 % |
| PolyT, 6× (zoomed out) | 0.135 | 1 / 11 / 64 % |
| best stock: two-pass 3× + 6× | 0.179 | 4 / 21 / 45 % |

## 2. A few real labels set a high bar (~0.40)

![chronology](figures/story_2_chronology.png)

| run (chronology log) | AP@0.5 | what it taught us |
|---|---|---|
| stock | 0.150 | |
| synthetic only, first renderer, zero real labels | **0.236** | fake images alone teach (+57 %) |
| real only, 87 crops from 3 samples | **0.402** | a few real labels give 2.7× stock |
| synthetic + real mixed (8 variants) | 0.335–0.380 | **never beat real only** |

In the mix, a naive renderer (0.356) beat our first realistic-looking one (0.335). Looking real to us didn't make it
more useful to Cellpose.

## 3. How we calibrated the generator, and how we know it worked

![calibration](figures/story_3_calibration.png)

- **The renderer** builds each image in layers: cytoplasm, vacuoles, wall rims, nuclei, then microscope blur and camera
  noise. The cell outlines come from virtual slices through 3D MorphoGraphX meshes, so every label is exact.
- **Calibration** means we don't guess the settings. We measured real images (brightness, wall contrast, texture,
  noise), rendered thousands of random settings, and **kept only the 300 of 2,361 (12.7 %) whose statistics fall inside
  the real range** (chronology log, 1:05 am). The final model's generator (`pipeline/scripts/calibrate.py`) does the same with 2,000 draws, keeping the best 10 %.
- **The check:** if fake images are realistic, stock Cellpose should find them as hard as real ones. Naive renders were
  far too easy (0.53–0.71) and the first renderer still too easy (0.34–0.35). **Calibrated v3 lands at 0.12–0.19, right
  around real (0.155–0.164)** (chronology log, 10:18 pm and 4:45 am).
- **Honest limit:** realistic isn't automatically useful. Trained on synthetic only, calibrated scored 0.275 vs
  uncalibrated 0.280. A classifier can still tell our renders from real ones (C2ST AUC 0.91, chronology log).

## 4. Synthetic first, then real: a VAL gain that shrank on TEST

| same 87 real crops (chronology log) | AP@0.5 |
|---|---|
| real only | 0.402 |
| real only, 60 epochs (same number of updates) | 0.400 |
| uncalibrated synthetic → real | 0.412 |
| **calibrated synthetic → real** | **0.438** |

- **First time synthetic beat real only: +0.038.** The 60-epoch control rules out "it just trained longer".
- **Five paired seeds:** +0.038, +0.031, +0.003, +0.020, −0.002, mean **+0.018** on VAL.
- **TEST (a separate frozen run on its own scorer):** real only 0.424 vs synthetic → real 0.427, 5-seed means, paired
  **+0.002**. With all the labels, the gain did not survive.
- **Always finish on real:** ending training on synthetic drops to 0.414 vs 0.481 (training-order test). A domain gap remains.

## 5. Where synthetic data pays: when labels are scarce

![labels](figures/story_4_labels.png)

| real labels (VAL) | real only | synthetic → real |
|---|---|---|
| 0 % | 0.150 (stock) | 0.235 (GAN-refined, zero labels) |
| **3 %** (mean of 4 picks) | 0.284 | **0.314 (+0.030, 4 of 4 picks, every CI above 0)** (E22) |
| 11 % | 0.404 | |
| 100 % | 0.401 | 0.401 (E18) |

- **Labelling ~11 % already matches 100 %.** Below that, fake-first pretraining adds +0.030 every time.
- Which 3 % you label matters more than the pretraining (0.242–0.336 across picks).
- Self-training from a weak 3 % model made it worse (0.277 → 0.258): its mistakes get taught as truth (E17).
- An independent small-data test on another split: callus 3 alone gained +0.016 (3/3 seeds), but that gain
  came from VAL callus 10 and vanishes on VAL 1 + 2 (`experiments/synthetic_dose_and_labels/RESULTS.md`). So the 3 %
  result rests on E22 alone.

## 6. The final test: scored once, picked before we looked

![test](figures/story_5_test.png)

**How the pick was made (E28, written ~00:30 before any TEST image was opened):**
1. **Top tier:** the best VAL card, plus every card whose strict CI against it includes 0.
2. **Within the top tier, most robust:** highest mean over unseen leaf tissue and ×0.67 / ×1.5 zoom.

That picked **Wallflower** (adit_v3: Cellpose-DINO, synthetic → real, 4 zoom levels + contrast boost + flips). We also
wrote down a prediction: **0.46–0.48**.

| TEST (callus 5, 7, 8, 11), shared scorer (E31) | stock Cellpose-SAM | **Wallflower** |
|---|---|---|
| AP@0.5 | 0.173 | **0.470** (2.7×; strict ΔF1 CI vs stock [+0.308, +0.388]) |
| F1 | 0.30 | 0.64 |
| precision (drawn cells that are real) | 48 % | 72 % |
| recall (real cells found) | 21 % | 58 % |
| tight outlines, AP@0.75 | 0.076 | 0.228 |
| per sample 5 / 7 / 8 / 11 | 0.134 / 0.170 / 0.079 / 0.242 | 0.440 / 0.423 / 0.331 / 0.600 |

All 9 frozen models (E31):

| model | VAL | TEST | VAL→TEST |
|---|---|---|---|
| **Wallflower (adit_v3)**: DINO, synthetic → real | 0.493 | **0.470** | −0.023 |
| combo_ens_tta: DINO + SAM averaged | 0.466 | 0.466 | 0.000 |
| adit_cpdino_real5_3scale: DINO, real only | 0.459 | 0.455 | −0.004 |
| combo_harsha3_tta: SAM, synthetic → real, 3-scale merge + flips | 0.468 | 0.451 | −0.017 |
| pratham_fr_real_e100_s2: SAM, real only | 0.448 | 0.449 | +0.001 |
| combo_harsha3: SAM, synthetic → real, 3-scale merge | 0.459 | 0.444 | −0.015 |
| team4_cal_then_real_both_s0: SAM, synthetic → real | 0.455 | 0.442 | −0.013 |
| samarth_v2: SAM, real, merge + cleanup | 0.435 | 0.409 | −0.026 |
| stock Cellpose-SAM | 0.150 | 0.173 | +0.023 |

- **The prediction held:** 0.470 sits inside 0.46–0.48.
- **Winner's curse, as predicted.** The models tuned hardest on VAL dropped most; the least-tuned held. The top two are a
  statistical tie, so we say "top tier", not "best".
- **Honest attribution.** Most of Wallflower's lead over real-only comes from the DINO backbone and multi-zoom
  inference. Synthetic pretraining adds about +0.006 at full labels (matched test). The synthetic-data claim
  rests on §5.

## 7. What a biologist actually gets

![biology](figures/story_6_biology.png)

| TEST (E32) | stock | Wallflower |
|---|---|---|
| cell area found | 23 % | **77 %** |
| giant cells found, count / area | 31 % / 23 % | **87 % / 89 %** |
| RNA molecules put in the right cell | 21 % | **61 %** (every sample: 69 / 55 / 49 / 78 %) |

- **Giant cells are our specialty.** 6 % of cells hold 56 % of the tissue area (TEST). A dedicated zoomed-out pass
  (the two-pass method, now in every top model) finds them.
- **Small cells are the open problem:** 38 % found on TEST, but they are only 1 % of the area.
- **RNA in the right cell** is the number spatial transcriptomics needs: each molecule assigned to the correct cell.

## 8. Robustness: conditions no model trained on (E28)

| model | leaf (unseen tissue) | zoom ×0.67 | zoom ×1.5 |
|---|---|---|---|
| Wallflower | **0.367** | 0.447 | **0.471** |
| stock | 0.248 | 0.137 | 0.159 |

Leaf is ~0.13 lower than callus for every trained model, but all still beat stock. Models with a fixed cell-size cutoff
(two-pass) are the most fragile when the zoom changes.

## 9. Limits and disclosures

- Small cells: 38 % found. Leaf ~0.13 below callus. Our renders are still distinguishable from real (AUC ~0.9).
- Only 2 VAL and 4 TEST samples, from one lab.
- Wallflower's inference settings were chosen from ~40 tries on VAL. That is why the TEST number, not VAL, is the
  headline.
- An earlier, discarded generator calibration saw VAL 1, 2 and TEST 5, 7. The final weights were audited
  clean (E25).
- The GAN refiner learned its style from training images, so "zero labels" means zero labels, not zero real pixels.
- A second scorer gives a different stock number (0.212 on TEST, two channels, two-pass). Headlines use the shared
  scorer only (0.173).

## 10. Bonus track: re-stacking serial sections

- **Task:** put 86 + 16 cut slices back into one 3D stack automatically. Cell masks are given; there is no ground truth.
- **Method:** register neighbouring slices, solve all pairs together so error doesn't pile up, and screen out bad
  sections first.
- **Result:** error against blinded hand-clicked landmarks went **121 → 15 µm (~1.6 cells)** and **113 → 18 µm**. Before
  alignment, 5 % of landmarks were within 5 cells; after, 92 %.
- **Scramble test:** 92 of 96 deliberately scrambled sections recovered within 1 cell; 47 of 48 mirror flips caught.
- **Found a data defect:** align-1 section 41 holds several sections in one image; the input check excludes it.
- Align-2 cells are stretched ~5 % in one image direction, likely from mounting or imaging.

Code: [`bonus_alignment/`](bonus_alignment/).
