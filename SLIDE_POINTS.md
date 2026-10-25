# Team 4 slide points (Sun Oct 25)

**Format: 7-minute talk + 3 minutes of questions.** 10 main slides told as the story of the weekend, timed to 6:55.
Everything else is backup for Q&A.

Every number has a source in brackets. "Shared ruler" = Samarth's job 9/12 scorer (strict AP@0.5 = TP / (TP + FP + FN),
whole 12,000² samples, native resolution), which scored all 9 frozen models. The chronology slides (1, 3–5) use Harsha's
VAL scorer (callus 1+2, 3×); both scorers give stock exactly 0.150 on VAL, so those charts are comparable.

**Framing rule from the organizers' brief:** the challenge is *synthetic image generation*, and "the ultimate objective is
not simply visual realism, but whether synthetic image/mask pairs can improve segmentation of real images". So the
generator leads the story and the segmentation score is the evidence.

**Story in one line:** we started where stock Cellpose fails, learned that a few real labels set a high bar, failed to beat
it by mixing in synthetic images, made the images measurably realistic, found that synthetic-first-then-real works, saw
that gain shrink on the sealed test, and found where synthetic data really pays: when labels are scarce. As a team we
finished at 2.7× stock on 4 unseen samples, picked before we looked.

**Naming:** the demo site calls the final model **Wallflower** (= Adit's adit_v3). Use the same name on slides.

---

## Timing plan

| # | Slide | Chapter | Time | Suggested speaker |
|---|---|---|---|---|
| 1 | Where stock Cellpose fails | Ch 0 | 0:40 | Pratham |
| 2 | How we make labelled images | method | 0:50 | Harsha |
| 3 | First attempts: real labels set the bar | Ch 1–3 | 0:45 | Harsha |
| 4 | Making the images measurably realistic | Ch 4 | 0:30 | Harsha |
| 4b | Real vs synthetic: Adit's GAN refiner | Ch 4–7 | 0:30 | Adit |
| 5 | Breakthrough: synthetic first, then real | Ch 5 | 0:45 | Harsha |
| 6 | The sealed test, and where synthetic pays | Ch 6 | 0:50 | Samarth |
| 7 | Team result: Wallflower | Ch 7 | 0:40 | Adit |
| 8 | Giant cells and RNA | Ch 7 | 0:35 | Adit |
| 9 | Limits, next step, team | | 0:25 | Pratham |
| 10 | Bonus: re-stacking serial sections | | 0:30 | Harsha |
| | **Total** | | **7:00** | no spare: rehearse to time |

The chronology is mostly Harsha's track, so Harsha speaks for ~3:45. The rubric scores "each member's contribution is
clear": if that feels lopsided, Samarth can take slide 3 or Adit slide 2's generator half.

---

## Main deck

### 1. Where stock Cellpose fails (Ch 0, Fri 8:55 pm) (0:40)
- Plant spatial transcriptomics needs every cell outlined. Stock Cellpose on callus (VAL) [NOTES results table]:

| stock run | AP@0.5 | cells found small / medium / large |
|---|---|---|
| PolyT, 3× | **0.150** | 2 / 18 / 45 % |
| PolyT, 6× (zoomed out) | 0.135 | 1 / 11 / 64 % |
| PolyT + DAPI, 3× | 0.158 | 4 / 20 / 22 % |
| best stock: two-pass 3× + 6× | 0.179 | 4 / 21 / 45 % |

- Why: PolyT marks cytoplasm, not walls; vacuoles make one cell look like a ring; 94 % of cells show no nucleus in a
  section [Adit]; cell sizes span ~100×. **No single scale works**: zooming out finds big cells, zooming in small ones.
- Hand annotation is the bottleneck, so our goal is to generate labelled training images instead.
- Visual: real crop with stock outlines (**needs the organizers' OK**); fallback: the stock row as bars by cell size.

### 2. How we make labelled images (method) (0:50)
- Diagram: 3D labelled mesh → virtual sections → cell masks → synthetic PolyT + DAPI → Cellpose → real-image scoring.
- Geometry: MorphoGraphX meshes (callus, root, leaf, meristem…) cut at random positions, orientations and rotations, plus
  procedural tissue grown by cell-division rules. Every cell label is exact.
- Appearance: procedural biology layers (cytoplasm, vacuoles, wall rims, nuclei, blur, photon noise); later calibrated to
  real statistics and refined by a learned GAN.
- Scale: thousands of pairs (e.g. 3,103 tiles from 1,600 sections across 5 meshes; 500 tiles in 40 s, bit-exact
  reproducible) [Samarth E01/G01].
- Split fixed on day 1: train 9, 3, 4 (+ 6, 10), choose on VAL 1, 2, **TEST 5, 7, 8, 11 scored once**.
- Visual: the diagram + `geometry_v2_examples.png` (synthetic only).

### 3. First attempts: real labels set the bar (Ch 1–3, Fri 11 pm – Sat morning) (0:50)
One chart, VAL AP@0.5 [NOTES results table]:

| run | AP@0.5 | what it taught us |
|---|---|---|
| stock | 0.150 | |
| real only, **DAPI** | 0.309 | DAPI alone is weaker |
| real only, **PolyT** (87 crops, 3 samples) | **0.385** | a few real labels give 2.6× stock |
| real only, **PolyT + DAPI** | **0.403** | small, one-seed gain (see caveat) |
| **synthetic only**, first renderer, no real crops | **0.236** | synthetic alone teaches (+57 %) |
| synthetic + real mixed (8 runs) | 0.335–0.380 | **never beat real only** |

- **The bar for synthetic data became ~0.40, not 0.15.**
- Honest beat: in the mix, a **naive** renderer (0.356) beat our first realistic-looking one (0.335). Looking real to us
  didn't help Cellpose.
- Why: stock Cellpose found our first images far too easy (0.34–0.35 vs real 0.155) [NOTES 10:18 pm].
- Caveat: PolyT + DAPI over PolyT (+0.018) is within seed noise, and Adit and Samarth found no DAPI gain.
- Visual: this table as a bar chart, real-only bars in one colour, synthetic in another, stock as a baseline line.

### 4. Making the images measurably realistic (Ch 4, Sat 12:48 – 4:45 am) (0:40)
- **Calibration:** render thousands of candidate settings, keep only images whose statistics fall inside the real ranges
  (300 of 2,361 kept, 12.7 %) [NOTES 1:05 am].
- **Renderer v3:** DAPI built mostly from PolyT cytoplasm, fainter walls, softer rims [NOTES 2:12 am].
- **Now as hard as real:** stock Cellpose scores v3 images 0.19 / 0.12 vs real 0.164 (was 0.34 for v1, 0.53–0.71 naive)
  [NOTES 4:45 am].
- **But realistic ≠ useful on its own:** as synthetic-only training data, calibrated 0.275 vs uncalibrated 0.280
  [NOTES 10:58 am]. Adit hit the same wall (his statistically closer v2 trained worse, 0.170 vs 0.216).
- Visual: synthetic only (no real panel needed here; the real comparison is slide 4b): naive → v1 → calibrated v3.

### 4b. Real vs synthetic: Adit's GAN refiner (0:30)
- **Figure: Adit's `refiner_heldout.png`** (branch `synthetic-pipeline-organs`, `synthetic-pipeline/results/`; made by
  `scripts/refiner_figure.py`). Each row: our procedural render → **GAN-refined** → **real PolyT of the same mask** →
  refined with the mask outline on top.
- How it works: render the generator on a real DEV mask, pair it with the real image of that mask, and train pix2pix
  (U-Net + PatchGAN) to learn only the difference: texture and noise. The cells stay where the mask puts them (column 4).
  Harsha and Adit reached this hybrid idea independently.
- It helps training: synthetic-only 0.216 → **0.235** with the refiner (VAL), Cellpose's best with zero real labels [Adit].
- Say honestly:
  - The 4 rows are pairs **held out from the refiner's training**, but they are DEV crops (callus 9, 3, 4), not VAL or TEST.
  - Row 1: where our geometry differs from the real tissue, the refiner invents plausible texture; it still follows the outline.
  - The figure shows PolyT; the refiner makes DAPI too.
- **Contains real images: needs the organizers' OK** (Open item 1). Fallback: columns 1–2 only (synthetic), with the
  0.216 → 0.235 number.

### 5. Breakthrough: synthetic first, then real (Ch 5, Sat 11:46 am – 1:48 pm) (0:45)
| same 87 real crops, same seed | VAL 3× | two-pass |
|---|---|---|
| real only | 0.402 | 0.412 |
| **calibrated synthetic → real** | **0.438** | **0.450** |
| uncalibrated synthetic → real | 0.412 | |
| real only, 60 epochs (same number of updates) | 0.400 | |
[NOTES results table, 11:46 am, 12:45 pm]
- **First time synthetic beat real only: +0.038.** The 60-epoch control rules out "it just trained longer".
- Pre-set rule over seeds 0–2 (+0.038, +0.031, +0.003) picked it (1:48 pm). Five seeds: mean +0.018, 4 of 5 positive.
- Calibration mattered here even though it didn't for synthetic-only (0.438 vs 0.412, one seed).
- Visual: paired bars per seed (real only vs synthetic → real).

### 6. The sealed test, and where synthetic pays (Ch 6, Sat 9:15 pm) (0:50)
- Frozen at 7:09 pm, test scored once [NOTES 9:17 pm] (Harsha's scorer, two channels, two-pass):

| TEST | AP@0.5 |
|---|---|
| stock | 0.212 |
| synthetic only | 0.308 / 0.354 |
| real only, 5 seeds | 0.424 mean |
| synthetic → real, 5 seeds | 0.427 mean; **paired +0.002** |

- **With all labels, the gain didn't survive the test.** Fine-tuning doubles stock either way.
- **Where synthetic pays: scarce labels.** At 3 % of labels, synthetic pretraining adds **+0.030, 4 of 4 picks**, every CI
  above 0 (Samarth E22); Pratham replicated it (+0.016, 3/3). Labelling ~11 % already matches 100 % (0.404 vs 0.401).
- Rule learned: fake first, always finish on real (ending on fake costs ~0.07) [Adit].
- Visual: annotation curve, real only vs synthetic → real (number-only).

### 7. Team result: Wallflower (Ch 7) (0:45)
- The team moved to one shared scorer, swapped in the Cellpose-DINO backbone and better multi-scale inference, and
  pretrained on the GAN-refined images from slide 4b.
- **Wallflower** = DINO, synthetic → real. Pick rule written before TEST: top tier on VAL, then most robust on unseen leaf
  tissue and zoom [E28].
- **Predicted 0.46–0.48. Got 0.470 on TEST vs stock 0.173: 2.7×** (CI [+0.308, +0.388]); F1 0.64 vs 0.30 [E31].
- Every one of our 9 frozen models beat stock (0.41–0.47); the most VAL-tuned dropped most, as predicted.
- Honest line: most of the lead over real-only comes from the backbone and inference; synthetic adds ~+0.006 at full labels.
- Visual: TEST bar chart, 9 models + stock (number-only).

### 8. Giant cells and RNA: what a biologist gets (0:35)
- 6 % of cells hold **56 % of the tissue**. A dedicated zoomed-out pass (Harsha's two-pass, now in every top model) finds
  **87 % of them vs 31 %** for stock (TEST) [E32]. **77 % of cell area found vs 23 %.**
- **61 % of RNA molecules land in the right cell vs 21 %** for stock, on every test sample [E32].
- Visual: two bar pairs (area found, RNA in the right cell).

### 9. Limits, next step, team (0:30)
- **Limits:** small cells only 38 % found; leaf ~0.13 lower than callus; synthetic still distinguishable from real
  (classifier AUC ~0.9); 2 VAL and 4 TEST samples, one lab.
- **Next step:** human in the loop. Synthetic-pretrained model → label 3 % → the model drafts the next 7 %, the biologist
  corrects → ~full-annotation score at ~10 % effort (proposal, not run).
- Team strip: Adit (DINO, GAN refiner, Wallflower) · Harsha (renderer, calibration, two-stage, giant-cell pass, 3D frontend,
  bonus) · Pratham (baselines, replication, failure analysis) · Samarth (shared scorer, 3 % study, robustness, website).

### 10. Bonus track: re-stacking serial sections (0:30)
- Task: put 86 + 16 consecutive cut slices (sets align-1 / align-2) back into one 3D stack automatically, cell masks given,
  no ground truth.
- Method: register each neighbouring pair on the cell masks (rotation, shift and mirror-flip search, then fine
  refinement), solve all pairs together so error doesn't build up along the stack, and flag bad input sections first.
- **Result vs blinded hand-clicked landmarks: 121 → 15 µm (~1.6 cells) and 113 → 18 µm**; 92 % of landmarks within 5 cells,
  vs 5 % before [NOTES 11:58 pm].
- **Stress test:** sections deliberately scrambled, then recovered within 1 cell 92 / 96 times; mirror flips caught
  47 / 48 (align-1) [NOTES 11:42 pm].
- **Found a data defect:** align-1 section 41 holds several sections in one image; the input check excludes it.
- Visual: `landmark_errors.png` (number-only). Side views and flip GIFs show real images (NC State only).

---

## Consolidated results (every number the deck may use)

### 0. Chronology: Harsha's VAL runs (callus 1+2, 3×) [NOTES results table]
| chapter | run | AP@0.5 | AP@0.75 | found S / M / L |
|---|---|---|---|---|
| 0 | stock PolyT 3× | 0.150 | 0.070 | 2 / 18 / 45 % |
| 0 | stock PolyT 6× | 0.135 | 0.089 | 1 / 11 / 64 % |
| 0 | stock PolyT + DAPI 3× | 0.158 | 0.073 | 4 / 20 / 22 % |
| 0 | stock two-pass (best stock) | 0.179 | 0.093 | 4 / 21 / 45 % |
| 1 | real only DAPI | 0.309 | 0.147 | 1 / 33 / 70 % |
| 1 | real only PolyT | 0.385 | 0.194 | 12 / 45 / 73 % |
| 1 | real only PolyT, two-pass | 0.399 | 0.209 | 12 / 45 / 89 % |
| 1 | real only PolyT, 5 samples | 0.401 | 0.186 | 16 / 49 / 70 % |
| 1 | real only PolyT + DAPI | 0.403 | 0.193 | 11 / 47 / 76 % |
| 2 | synthetic only (v1 renderer) | 0.236 | 0.082 | 15 / 35 / 72 % |
| 3 | v1 synthetic + real, 50/50 | 0.335 | 0.173 | |
| 3 | naive synthetic + real | 0.356 | 0.179 | |
| 3 | synthetic on real DEV masks + real | 0.365 | 0.180 | |
| 3 | calibrated + real, 50/50 | 0.370 | 0.175 | |
| 3 | v2b + real | 0.376 | 0.177 | |
| 3 | calibrated, 80 % real | 0.380 | 0.187 | |
| 4 | synthetic only, uncalibrated two-channel | 0.280 | 0.098 | |
| 4 | synthetic only, calibrated two-channel | 0.275 | 0.097 | |
| 5 | real only, two channels (seed 0, A100) | 0.402 | 0.191 | 11 / 47 / 77 % |
| 5 | real only, 60 epochs | 0.400 | 0.205 | |
| 5 | uncalibrated synthetic → real | 0.412 | 0.199 | |
| 5 | **calibrated synthetic → real** | **0.438** (two-pass 0.450) | 0.206 | 13 / 53 / 78 % |
| 5 | 5 paired seeds, synthetic → real minus real only | +0.038, +0.031, +0.003, +0.020, −0.002 (mean +0.018) | | |
| 6 | TEST: stock / synthetic only / real only / synthetic → real | 0.212 / 0.308–0.354 / 0.424 / 0.427 | | |

Difficulty probe (stock Cellpose AP on each image set; closer to real = more realistic): real 0.155–0.164; naive
0.53–0.71; v1 0.34–0.35; calibrated v3 0.19 / 0.12 [NOTES 10:18 pm, 4:45 am].

### A. Headline: TEST, one shot (callus 5, 7, 8, 11; shared ruler) [E31, E32]
| metric | stock Cellpose-SAM | **Wallflower** |
|---|---|---|
| strict AP@0.5 (official) | 0.173 | **0.470** (2.7×; CI vs stock [+0.308, +0.388]) |
| predicted before scoring | | 0.46–0.48 |
| F1 | 0.30 | 0.64 |
| precision (drawn cells that are real) | 48 % | 72 % |
| recall (real cells found) | 21 % | 58 % |
| tight outlines, AP@0.75 | 0.076 | 0.228 |
| cells found, small / medium / large | 11 / 20 / 32 % | 36 / 54 / 87 % |
| cell area found | 23 % | 77 % |
| giant-cell area found (6 % of cells, 56 % of area) | 23 % | 89 % |
| RNA molecules in the right cell | 21 % | 61 % |
| per sample, callus 5 / 7 / 8 / 11 | 0.134 / 0.170 / 0.079 / 0.242 | 0.440 / 0.423 / 0.331 / 0.600 |

### B. All 9 frozen models on TEST [E31]
| model | who | VAL | TEST |
|---|---|---|---|
| **Wallflower** (adit_v3): DINO, synthetic → real | Adit | 0.493 | **0.470** |
| combo_ens_tta: DINO + SAM averaged | Samarth (Adit + Harsha models) | 0.466 | 0.466 |
| adit_cpdino: DINO, real only | Adit | 0.459 | 0.455 |
| combo_harsha3_tta | Samarth (Harsha model, Adit merge) | 0.468 | 0.451 |
| pratham_fr_real: SAM, real only | Pratham | 0.448 | 0.449 |
| combo_harsha3 | Samarth | 0.459 | 0.444 |
| team4_cal_then_real_both_s0: SAM, synthetic → real | Harsha | 0.455 | 0.442 |
| samarth_v2: SAM, real, merge + cleanup | Samarth | 0.435 | 0.409 |
| stock Cellpose-SAM | | 0.150 | 0.173 |
- Top two are a statistical tie. Most VAL-tuned dropped most (−0.023 to −0.026); least-tuned held (0.000, +0.001).

### C. Synthetic data: what it does
| evidence | numbers | split | source |
|---|---|---|---|
| Zero real labels: naive → calibrated → + GAN refiner | 0.150 → 0.154 → 0.216 → **0.235** | VAL | Adit |
| Same masks, better painter | 0.168 → 0.277 | VAL | Samarth E06 |
| Synthetic-only on TEST | 0.308 and 0.354 vs stock 0.212 (Harsha's scorer, not the shared ruler) | TEST | NOTES 9:17 pm |
| **3 % labels: real only vs synthetic → real** | **0.284 → 0.314 (+0.030, 4 of 4 picks)** | VAL | Samarth E22 |
| Replication on smallest sample | +0.016, 3 of 3 seeds | VAL | Pratham |
| 11 % labels | 0.404 vs 0.409 (neutral) | VAL | E18 |
| All labels | 0.401 vs 0.401; Adit +0.006 | VAL | E18, Adit |
| All labels, 5 paired seeds | +0.018 on VAL → **+0.002 on TEST** | TEST | NOTES 9:17 pm |
| Ending training on synthetic | 0.414 vs 0.481 real only | VAL | Adit |

### D. How much labelling is needed [E15, E17, E16, E22]
| real labels | VAL AP@0.5 |
|---|---|
| none, stock | 0.150 |
| none, self-training (2 rounds) | 0.205 → 0.221 |
| 3 % (mean of 4 picks; range 0.242–0.336) | 0.284 |
| 3 % + synthetic pretraining | 0.314 |
| 11 % | 0.404 |
| 100 % | 0.401 |
- Self-training from a weak 3 % model: 0.277 → 0.258 (worse).

### E. What drove the team score: Adit's ladder (VAL, his scorer) [Adit RESULTS]
| step | AP@0.5 | gain |
|---|---|---|
| stock | 0.150 | |
| fine-tuned Cellpose-SAM, real | 0.409 | +0.259 |
| Cellpose-DINO instead of SAM | 0.431 | +0.022 |
| 3-scale merge + flips | 0.464 | +0.033 |
| + 2× size rule, 4× pass, CLAHE | 0.481 | +0.017 |
| + synthetic pretraining = Wallflower | 0.487 (0.493 on the shared ruler) | +0.006 |
- Samarth's own ladder (shared ruler): 0.150 → 0.341 → 0.401 (crops that include empty slide) → 0.415 → 0.435.

### F. Realism and robustness
- A classifier still tells our renders from real (AUC 0.90) [HANDOFF].
- Unseen leaf tissue: Wallflower 0.367 vs stock 0.248. Zoom ×0.67 / ×1.5: 0.447 / 0.471 vs 0.137 / 0.159 [E28].

### G. Bonus track [NOTES 11:42 pm–12:08 am]
- Error vs blinded landmarks: 121 → 15 µm (align-1), 113 → 18 µm (align-2); within 5 cells 5 % → 92 %.
- Scramble test: 92 / 96 recovered, mirror flips 47 / 48 (align-1); align-2 81 / 96.
- Data defect found: align-1 section 41.

### H. Site vs slides: fix on the site so both match (frontend work)
1. **Ladder top bar** says Wallflower **0.487** (Adit's scorer). The shared ruler gives **0.493** on VAL; the headline should
   be TEST **0.470**.
2. **Size chart** ("ours" small / medium / large 0.23 / 0.52 / 0.91) is **samarth_v2**, while "ours" everywhere else on the
   site is Wallflower. Use Wallflower TEST 36 / 54 / 87 % vs stock 11 / 20 / 32 %.
3. **Callus 1 score** shows 0.515 (Adit's card); the shared ruler gives 0.520 [E27].
4. **Two limitations are on the site but not in the slides:** "some expert masks started as Cellpose output" and "pixel
   size 0.108 µm and section thickness 10 µm are assumptions". Neither has a source in RESULTS.md; confirm with Samarth
   before putting them on a slide.

---

## Backup slides (for the 3 minutes of questions)
- **Metric explainer:** AP = TP / (TP + FP + FN) is stricter than F1 or COCO mAP; 0.470 = F1 0.64. PolyT callus is ~4×
  harder for stock Cellpose than easier stains (Adit's protocol table).
- **All 9 models on TEST with VAL → TEST drop** (table B).
- **Robustness table:** leaf 0.367 vs stock 0.248; zoom ×0.67 / ×1.5 0.447 / 0.471 vs 0.137 / 0.159 [E28].
- **What didn't work:** mixing synthetic into real (8 runs, never beat real-only); single realism layers (none mattered);
  transcript density as input (0.383 vs 0.409); diffusion refinement (over-smoothed, failed its check); PolyT + DAPI input
  (no consistent gain).
- **Realism audit table** (wall contrast, cell size, brightness variation vs real) [Samarth G02].
- **Disclosures:** Wallflower's inference chosen from ~40 VAL settings; an earlier discarded calibration of Adit's saw VAL
  and two TEST samples (weights audited clean); 10 of 50 procedural masks borrow DEV outlines; the GAN learned style from
  DEV images, so "zero labels" means zero labels, not zero real pixels.
- **Bonus details** (Harsha): align-2 scramble test 81 / 96, every failure on the fragmented tip sections; fragmented tips
  86 → 25 µm and 189 → 27 µm; align-2 cells are stretched ~5 % in one image direction, likely from mounting or imaging
  (inference), offered as a shape-corrected stack; piecewise refinement tried and rejected (no consistent gain).
  [NOTES 11:42 pm–12:08 am]
- **Compute:** team VMs (T4), Brev A100, H100, Hazel L40S, AWS `awsbig`.

## Likely questions (one-line answers)
- *Why is your AP lower than teams quoting 0.8?* Stricter metric on whole samples, and a harder stain (backup: metric).
- *Did anything leak from TEST?* No choice used TEST; the pick was written before scoring; Adit's early exposure is
  disclosed and the weights were audited (backup: disclosures).
- *Synthetic adds only +0.006 at full labels, so why bother?* Labels are the expensive part: at 3 % it adds +0.030 every
  time, and with zero labels it takes stock 0.150 → 0.235.
- *Why two stock numbers (0.212 and 0.173)?* Different settings: two channels with two-pass vs PolyT single pass. The
  headline uses the shared one, 0.173.
- *Why DINO?* Better in our one matched comparison (+0.022); we didn't test why.
- *Why not microsim / CytoPacq?* Prepare one sentence: our renderer models the same effects (blur, photon noise,
  background) and was calibrated to real image statistics.
- *Did you use the transcripts?* Yes, for evaluation (61 % vs 21 % in the right cell); as an input channel they hurt.
- *Why only Cellpose?* The question was whether synthetic data helps, so we held the segmenter fixed and varied the data.
  Within Cellpose we compared two foundation-model backbones (SAM, DINO). PlantSeg was considered but is built for
  cell-wall stains, while PolyT marks cytoplasm; a PlantSeg baseline is a natural next step.
- *Bonus: how do you know the alignment is right without ground truth?* Blinded hand-clicked landmarks (scored, not tuned
  on) plus a scramble test where we know the true answer.

---

## Rubric coverage

| Rubric criterion | Main slides | Status |
|---|---|---|
| Working pipeline; organized, documented, reproducible | 2 | Covered. Say "repo, model cards, `predict.py`, fixed seeds" in one breath |
| Sensible use of existing tools | 2 | Partly: MorphoGraphX, Cellpose-SAM, Cellpose-DINO; **no microsim/PanSeg/CytoPacq** (Q&A answers ready) |
| Technical approach: 3D → 2D, orientations; creativity, hybrid, transcripts | 2, 4, 7, 8 | Covered |
| Scale & robustness: many varied pairs, iteration, AWS | 2, 3–6, 10 + backup | Covered: the chronology *is* the iteration evidence. The bonus scramble test ran on AWS `awsbig`. **Confirm AWS wording** |
| Biological realism | 4, 4b | Adit's `refiner_heldout.png` is the real vs synthetic side-by-side; **its real column needs the OK** |
| Quantitative evaluation: helps, vs baseline, honest, justified | 3, 5, 6, 7 | Covered, strongest section |
| Scientific thinking: why hard, limits, failures, transcripts, channels | 1, 3, 8, 9 | Covered; channels now on slide 3 |
| Clarity: mixed audience, logical story | all | Chronological: problem → attempts → breakthrough → test → result |
| Evidence & visuals | 3–8 | Number-only charts ready; **side-by-side and overlays wait on the OK** |
| Delivery & teamwork | timing plan, 9 | Speakers assigned; Harsha-heavy, rebalance if needed; rehearse to 6:55 |

## Open items
1. **Real images on slides:** ask the organizers. Without the OK, slides 1 and 4b use the fallback visuals listed.
2. **Rehearse once with a timer: the plan is exactly 7:00.** Slides 3 and 6 are the most likely to run long. If over,
   move slide 10 to backup and mention the bonus in one sentence on slide 9.
3. **AWS:** confirm which machines the rubric counts.
4. **DATA_PACK fixes before charts are made:** Harsha's TEST line (0.441 seed 0, not 0.427); "fake first is neutral" should
   cite the TEST +0.002; self-training is not a fake-image result; drop the training-order ranking except "ending on fake
   hurts"; §8 says "sectioning compression" for align-2, but NOTES 12:08 am corrected it to a stretch fixed in the image
   frame, more likely from mounting or imaging.
5. **Site numbers** (section H) should match the slides before the demo.
