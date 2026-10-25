# Slide notes (collected Sun Oct 25)

## TEST result (E31; callus 5, 7, 8, 11, scored once, pick made beforehand)
- **adit_v3 TEST 0.470** (VAL 0.493; predicted 0.46–0.48) vs stock 0.173 → **2.7×**; F1 0.64 vs 0.30; CI vs stock [+0.308, +0.388].
- Top on TEST too; combo_ens_tta 0.466 is a statistical tie. Every trained model beats stock with CIs far from 0.
- Winner's curse, as predicted: the most VAL-tuned models dropped most (v3 −0.023); the least-tuned held (ensemble 0.000).
- Slide line: "Picked before we looked: 0.47 on 4 unseen callus samples, 2.7× stock Cellpose."

Sources: RESULTS.md E22 (3 % replication), E25 (Adit audit), E27 (verify), E28 (robustness + pick), E29/E30 (sizes, area).

## Headline model
- **adit_v3**: Cellpose-DINO, trained on fake images first, then real crops; 4 scales + CLAHE + flips.
  - VAL 0.493 strict AP@0.5 (stock 0.150).
  - Pre-registered pick (E28): only card in the top tier, most robust (leaf 0.367 = best on unseen tissue).
- Honest attribution: vs Adit's real-only model, most of v3's lead comes from how it is run, not the fake stage (+0.006 by Adit's matched test).

## Friendly metrics (always show stock on the same ruler)
| metric | stock | adit_v3 |
|---|---|---|
| F1 = 2·AP/(1+AP) | 0.26 | 0.66 |
| precision (drawn cells that are real) | 44 % | 77 % |
| cell area found / area outline covers | 30 % / 24 % | 80 % / 72 % |
| giant cells found (count / area) | 45 % / 29 % | 94 % / 94 % |
| RNA in the right cell | 20 % | 64 % (top cards 60–65 %) |
| strict AP@0.5 (official) | 0.150 | 0.493 |
- TEST (E32): area found 77 % vs 23 %; giant cells 87 % / 89 % area vs 31 % / 23 %; RNA in the right cell 61 % vs 21 %.
- Slide line (TEST): "On 4 unseen samples we find 77 % of the cell tissue vs 23 % for stock, and 89 % of the giant cells that hold half of it."
- Avoid: "easiest 25 % tiles 0.727" (cherry-picked).

## Specialty: giant cells (graduate-student feedback: say what we specialised in)
- 6 % of cells (≥ 100,000 px²) hold 54 % of the cell area (VAL 1+2).
- Every top model has a dedicated zoomed-out pass for them (6× pass, ≥ 50,000 px²). Large-cell recall goes 44 % → 94 %.
- Open problem: small cells (24 % found; 1 % of area).

## Fake → real: the honest story
- Fake images help most when labels are scarce: +0.030 at 3 % annotation, 4/4 repeats, every CI excluding 0 (E22).
- Fake images alone teach a lot: zero real labels, 0.150 → 0.235 (Adit, GAN-refined) / 0.221 (ours, self-training).
- Realism matters: naive outlines 0.154 → calibrated 0.216 → + GAN refiner 0.235 (Adit).
- Order matters: fake → real 0.487 > real 0.481 > real → fake 0.414. Always finish on real (domain gap).
- With plenty of labels, fake first is neutral (+0.000 to +0.006). It never hurt, so the rule is "always fake first, then real".
- Annotation cliff: 3 % → 0.28, ~10 % → 0.40 ≈ 100 %. Labelling about 10 % gets nearly everything.

## Future work / how a biologist would use it: human in the loop
1. Start from the fake-pretrained model (no labels needed).
2. Label ~3 %, then train.
3. The model draws the next ~7 %; the biologist **corrects** the outlines instead of drawing them, which is much faster.
4. Train on the corrected ~10 %; per our data that is ≈ the full-annotation score.
- Evidence that the human fix is needed: training on the 3 % model's own uncorrected guesses went DOWN (0.277 → 0.258, E14 v2_low03_st).
- Not run (no time before the freeze); a proposal, not a result.

## Caveats to state
- Adit's settings were picked from ~40 tries on the same 2 VAL images. TEST and leaf/zoom are the checks.
- An earlier, discarded generator calibration of Adit's saw VAL 1, 2 and TEST 5, 7 (disclosed in his notes; the weights are clean).
- Harsha scored his own frozen models on TEST at 9:15 pm Sat; our pick was made without reading those numbers.
- Leaf is about 0.13 below callus for every model: a generalization gap remains.
