# All sprint results in one place (state 2026-10-24 22:50 EDT)

Official metric = strict team evalkit (`team_eval.py`), two-pass inference (3x + 6x), all 4 VAL samples
(callus 1, 2, 6, 10), AP@0.5 unless stated. Lenient = our `evaluate.py` on the 18 VAL crops (diagnostic only).
Every model: init cpsam, DAPI + PolyT, 100 epochs x 100 patches = 10,000 optimizer steps; synthetic patches
replace real ones (same budget). Seeds 0-2; paired = same seed. TEST never touched. Full tables:
`tables/sprint_report.md`; curve: `figs/annotation_efficiency.png`.

## TEAM COMPARISON (VAL callus 1 + 2 only; added 2026-10-25 01:50)
Comparisons with other team members' models use VAL callus 1 + 2 ONLY: Adit's models trained on callus 6 and 10,
which are in our 4-sample validation, so our all-4 scores cannot be compared with his. Strict team evalkit.
| Model | Backbone | Labelled train specimens | Inference | AP@0.5, VAL 1 + 2 | Seeds |
|---|---|---|---|---|---|
| Adit v3 (synthetic pretrain -> real) | Cellpose-DINO | 5 (callus 9, 3, 4, 6, 10) | 4 scales + TTA + CLAHE, rules tuned on VAL 1 + 2 | 0.493 | 1 |
| combo_harsha3_tta | team | see harsha branch | + TTA | 0.468 | - |
| team ensemble | team | - | ensemble | 0.466 | - |
| Adit pre-v1 (real only) | Cellpose-DINO | 5 | 3 scales + TTA | 0.459 | 1 |
| **Ours: real-only 200 ep** | Cellpose-SAM | 3 (callus 9, 3, 4) | 2x + 3x merge | **0.458 ± 0.005** | 3 |
| Harsha | team | see harsha branch | - | 0.455 | - |
| Pratham (earlier model, as scored by the team) | Cellpose-SAM | 3 | - | 0.448 | 1 |
| **Ours: real-only 100 ep (final-model rule)** | Cellpose-SAM | 3 | team two-pass | **0.440 ± 0.001** | 3 |
| samarth_v2 | team | see samarth branch | - | 0.435 | - |
| stock Cellpose-SAM | Cellpose-SAM | 0 | 3x | 0.150 | - |
| **Ours 200 ep + Adit's inference** (4 scales + TTA + CLAHE) | Cellpose-SAM | 3 | Adit's frozen rules | **0.482** (+TTA only 0.483) | 1 ckpt (best of 3 seeds on VAL 1 + 2) |
| **Ours 100 ep + Adit's inference** (4 scales + TTA + CLAHE) | Cellpose-SAM | 3 | Adit's frozen rules | **0.467** (multiscale only 0.469) | 1 ckpt |
Team rows quoted from the team's strict-evalkit table; Adit's training data and recipe from his
`synthetic-pipeline/final_candidate_v3/card.txt` and `RESULTS.md`.

**Why Adit v3 scores higher (his own ladder, VAL 1 + 2):** Cellpose-SAM real 0.409 -> DINO backbone 0.431 (+0.022)
-> 3-scale + TTA 0.464 (+0.033) -> 2x/4x passes + CLAHE 0.481 (+0.017) -> synthetic pretraining 0.487 (+0.006, one
seed; his words: "about the size of seed-to-seed noise"). So the gap comes mainly from the backbone, inference
engineering and two additional labelled specimens (6, 10), not from synthetic data; and his inference rules were
selected on VAL 1 + 2, so his number is somewhat optimistic. This is not an unbiased like-for-like comparison with
our 3-specimen models, and our split forbids training on callus 6 / 10 to equalise the data.

## INFERENCE ENGINEERING: Adit's pipeline on our cpsam checkpoints (no retraining; 2026-10-25 02:00)
`infer_ms.py` (port of Adit's `predict.py`: same scales, merge rules, TTA, cv2 CLAHE; our 2-channel input), strict team
evalkit. Checkpoint `fr_real_e100_s2` (chosen by the final-model rule before the run). One checkpoint, one run per
variant: a candidate, not a proven gain. This is inference engineering, NOT a synthetic-data gain.
| Inference | VAL 1 + 2 AP@0.5 | AP@0.75 | precision | recall S / M / L | s / sample | All 4 VAL AP@0.5 |
|---|---|---|---|---|---|---|
| team two-pass (reproduced: 0.441 vs stored 0.442) | 0.441 | 0.223 | 0.79 | 0.15 / 0.51 / 0.92 | 18 | 0.477 |
| **Adit multiscale (3x/6x/4x/2x merge)** | **0.469** | 0.220 | 0.76 | 0.16 / 0.56 / 0.92 | 67 | 0.491 |
| multiscale + TTA | 0.462 | 0.231 | 0.76 | 0.16 / 0.55 / 0.94 | 121 | 0.489 |
| multiscale + TTA + CLAHE | 0.467 | 0.232 | 0.77 | 0.16 / 0.55 / 0.94 | 212 | 0.493 |
The gain is the multiscale merge (medium-cell recall 0.51 -> 0.56; precision 0.79 -> 0.76); TTA and CLAHE add nothing
on VAL 1 + 2 for this checkpoint (they recover AP@0.75). Small-cell recall barely moves.

Checkpoint `fr_real_e200_s1` (best of 3 seeds on VAL 1 + 2 with ds2+ds3, so somewhat optimistic):
| Inference | VAL 1 + 2 AP@0.5 | AP@0.75 | precision | recall S / M / L | s / sample | All 4 VAL AP@0.5 |
|---|---|---|---|---|---|---|
| team two-pass (reproduced: 0.458 vs stored 0.458) | 0.458 | 0.218 | 0.77 | 0.20 / 0.54 / 0.94 | 28 | 0.476 |
| Adit multiscale | 0.472 | 0.214 | 0.72 | 0.21 / 0.59 / 0.95 | 110 | 0.482 |
| **multiscale + TTA** | **0.483** | 0.228 | 0.74 | 0.19 / 0.59 / 0.95 | 195 | 0.491 |
| multiscale + TTA + CLAHE | 0.482 | 0.234 | 0.75 | 0.19 / 0.59 / 0.95 | 336 | **0.494** |
Here TTA helps (+0.011 over multiscale); +0.020 over the checkpoint's own ds2+ds3 (0.463). Across both checkpoints the
reliable part is the multiscale merge (+0.014 / +0.028); TTA/CLAHE are mixed. Full table: `tables/sprint_ms_report.md`.

**Sprint arms rescored with ds2+ds3 on VAL 1 + 2 (paired vs real-only 100 ep, 3 seeds):** +10% v5 +0.003 ± 0.005
(2/3 up), +25% v5 +0.002 ± 0.003 (3/3 up), failure-targeted -0.001 ± 0.005: within noise, conclusion unchanged.

**Extra real tissue, callus + 25% IM + SAM, 3 seeds (paired vs callus-only):** all 4 VAL +0.005 / +0.001 / -0.015
(mean -0.003); VAL 1 + 2 +0.005 / +0.011 / -0.010 (mean +0.002 ± 0.011). Not replicated: no gain from extra real tissue.

## NEW INFERENCE TECHNIQUES on top of Adit's inference (no retraining; 2026-10-25 03:15)
`infer_new.py` + `infer_f1.py`, settings fixed before the run, strict team evalkit, same two checkpoints, one run each.
VAL 1 + 2 AP@0.5 (Δ vs our model + Adit's inference in brackets); full tables with AP@0.75, precision, recall by size,
FP, runtime and per sample: `tables/sprint_new_report.md`.
| Inference | e100_s2 | e200_s1 | e100_s2 all 4 VAL | e200_s1 all 4 VAL |
|---|---|---|---|---|
| baseline: stock cpsam_v2, team two-pass | 0.186 | 0.186 | 0.224 | 0.224 |
| our model, team two-pass | 0.442 | 0.458 | 0.478 | 0.476 |
| **our model + Adit's inference (ms + TTA)** | **0.464** | **0.483** | **0.490** | **0.491** |
| N1 shifted-grid flows | 0.466 (+0.003) | 0.479 (-0.004) | 0.492 (+0.002) | 0.489 (-0.002) |
| N2a confidence-aware fusion | 0.454 (-0.010) | 0.479 (-0.004) | 0.482 (-0.008) | 0.489 (-0.002) |
| N2b + confident small 2x cells | 0.456 (-0.007) | 0.481 (-0.002) | 0.486 (-0.005) | 0.488 (-0.003) |
| N3 cross-scale split of merged cells | 0.466 (+0.003) | 0.485 (+0.003) | 0.490 (+0.000) | 0.490 (-0.001) |
| N4a/b flow fusion across scales | 0.401 (-0.062) | 0.423 (-0.060) | 0.443 (-0.047) | 0.453 (-0.038) |
| N4c Adit + fused-flow cells | 0.462 (-0.001) | 0.482 (-0.000) | 0.489 (-0.001) | 0.491 (-0.000) |
| N5 Adit + PolyT-model cells | 0.459 (-0.005) | 0.484 (+0.001) | 0.486 (-0.004) | 0.490 (-0.001) |
| C1 shifted-grid + confident small | 0.460 (-0.004) | 0.476 (-0.007) | 0.489 (-0.002) | 0.486 (-0.005) |
| N6 Adit + small cells from a native 1x pass | 0.448 (-0.015) | 0.473 (-0.009) | not run | not run |
Verdict: nothing beats Adit's inference beyond noise (best: N3 +0.001 mean, 3/4 up). Flow fusion breaks large cells
(large recall 0.95 -> 0.64). Small cells are a model limit, not an inference one: admitting every small 2x cell
changed nothing (N2c = N2b) and a native 1x pass finds few (small recall +0.01 to +0.03, FP +40 to +100). Keep Adit's
inference as is; stop inference engineering here.

## LEAF EXPERIMENT: callus + leaf, and everything in one (user-approved use of the leaf test organ; 2026-10-25 04:40)
Design fixed before any leaf score (EXPERIMENT_LOG "LEAF EXPERIMENT"): 2-fold over the 2 labelled leaves (train on
one, score the other), 12 fixed 6,000 px blocks per leaf (>= 20% labelled, seed 2026), strict team-evalkit scoring,
100-epoch real-only recipe, equal patch share per organ, 3 seeds. Leaf cells: median diameter 180-188 px (callus 118),
so the leaf-matched factor is 5; only 13-14% of each leaf is labelled; ids are in drawing order (raster_order 0.55),
i.e. not raw Cellpose output. Callus TEST untouched; the callus final-model rule is unaffected. Full tables:
`tables/leaf_report.md`.
| Arm | held-out leaf AP@0.5 (both leaves) | AP@0.75 | precision | recall | recall S / M / L | callus VAL 1 + 2 | callus all 4 VAL |
|---|---|---|---|---|---|---|---|
| baseline: stock cpsam_v2 | 0.063 | 0.038 | 0.20 | 0.08 | 0.05 / 0.07 / 0.17 | 0.186 | 0.224 |
| callus only (our model) | 0.210 ± 0.004 | 0.103 | 0.75 | 0.23 | 0.07 / 0.14 / 0.66 | 0.440 ± 0.001 | 0.475 ± 0.003 |
| callus + IM + SAM (no leaf, 75/12.5/12.5) | 0.215 ± 0.002 | 0.096 | 0.77 | 0.23 | 0.06 / 0.14 / 0.70 | 0.442 ± 0.010 | 0.472 ± 0.008 |
| L3 callus + IM + SAM (no leaf, 33% each) | 0.209 ± 0.003 (n 2) | 0.105 | 0.80 | 0.22 | 0.03 / 0.14 / 0.69 | 0.438 ± 0.003 | 0.463 ± 0.004 |
| **L1 callus + one leaf (50/50)** | **0.444 ± 0.003** | 0.256 | 0.86 | 0.48 | 0.06 / 0.45 / 0.93 | 0.434 ± 0.005 | 0.468 ± 0.004 |
| L2 everything in one (callus + IM + SAM + leaf, 25% each) | 0.432 ± 0.005 | 0.244 | 0.85 | 0.47 | 0.06 / 0.44 / 0.91 | 0.433 ± 0.011 | 0.460 ± 0.004 |
Headline mode: two-pass at the leaf-matched factor (5x + 10x); the callus protocol (3x + 6x) gives the same ranking
(0.223 / 0.232 / 0.232 / 0.429 / 0.408). Conclusions: (1) our callus model already transfers to leaf (0.21 vs stock
0.06); (2) other tissues do not help leaf (+0.005 / -0.001); (3) ONE labelled leaf specimen doubles held-out leaf AP
(0.210 -> 0.444, 3/3 seeds x 2 folds; medium recall 0.14 -> 0.45, large 0.66 -> 0.93) at a small callus cost (-0.006
VAL 1 + 2, -0.007 all 4 VAL, ~1-2 sd); (4) everything in one is slightly worse than callus + leaf on both leaf (-0.012)
and callus (-0.008 all 4 VAL). Small leaf cells stay unsolved (recall 0.06). Caveats: 2 leaf specimens only; leaf is
no longer a sealed test organ (22 logged leaf scoring runs); masks cover 13-14% of the tissue.

## SCIENTIFIC CONCLUSIONS
1. Fine-tuning Cellpose-SAM on 3 hand-labelled callus specimens triples stock performance on unseen tissue
   (0.150 -> 0.458 ± 0.005 AP@0.5, VAL 1 + 2, 3 seeds); training longer than 200 epochs overfits the 18 crops.
2. A measured, calibrated renderer makes synthetic images much closer to real tissue (distance to real 3.9 -> 0.7;
   stock Cellpose AP on fakes 0.68 -> 0.42 vs 0.17 on real), but they remain easier than real tissue and look blotchy
   at the 256 px training-patch scale.
3. Adding synthetic images to real training does not improve real-tissue segmentation beyond seed noise at any dose
   or variant tested (10 %, 25 %, hard-case, failure-targeted, two-stage, 50 % mix), with matched step budgets and 3
   paired seeds. The one favourable single run (10 % seed 0, +0.018 on VAL 1 + 2) did not replicate (mean +0.002).
4. Synthetic images do not replace manual annotation in our data: one labelled specimen + synthetic (0.411) stays
   below two labelled specimens (0.435) on VAL 1 + 2.
5. Across the team, the large gains come from labelled data, the backbone and inference engineering; synthetic
   pretraining contributes at most a few thousandths (Adit +0.006, one seed).
6. Remaining errors concentrate on small cells (merged or missed) and medium cells with faint, elongated walls: more
   or targeted labels are the most promising next lever.

## OUR CONTRIBUTIONS
- Strict evaluation and leakage prevention: frozen split with a code guard, the team evalkit on whole samples, TEST
  never scored, a second (lenient) kit as a diagnostic only.
- Controlled experiments: 3 paired seeds, matched optimizer-step budgets, decision rules fixed before results.
- Synthetic realism measurements: TRAIN-only per-cell / per-image statistics and a fixed reference model.
- Annotation-efficiency experiments: 1 / 2 / 3 labelled specimens, synthetic calibrated per subset.
- Small-cell and failure analysis: LOSO on TRAIN and VAL missed-cell study.
- Real-versus-synthetic comparison figures: same-mask side-by-sides, renderer variants, VAL prediction overlays.

## TEAM PROTOCOL: strict team evalkit on VAL callus 1 + 2 only (added 2026-10-25 00:10)
All models below were always scored with the team's strict evalkit; the sections further down average all 4 VAL
samples (1, 2, 6, 10), which is NOT the team's protocol. This section uses VAL 1 + 2 only, as the team does.
Full tables: `tables/sprint_report_team_val_1_2.md`. 3 seeds unless marked; mean ± sd.

**Model ranking on VAL 1 + 2** (best inference mode per family; two-pass = team 3x + 6x, ds2+ds3 = our merge):
| Family | 3x | two-pass | ds2 + ds3 |
|---|---|---|---|
| real-only 200 ep (18 crops) | 0.444 ± 0.009 | 0.445 ± 0.013 | **0.458 ± 0.005** |
| real + 50% old mesh synthetic, 200 ep | 0.442 ± 0.001 | 0.446 ± 0.001 | **0.457 ± 0.002** |
| real-only 100 ep (the "0.475" model) | 0.431 ± 0.002 | 0.440 ± 0.001 | 0.446 ± 0.004 |
| two-stage mesh 100 -> real 100 | 0.435 ± 0.002 | 0.441 ± 0.002 | 0.446 ± 0.000 |
| real-only 300 ep | 0.440 ± 0.004 | 0.443 ± 0.007 | 0.442 ± 0.006 |
Team's own best (their numbers): two-stage 0.438 (seed 0) / 0.450 two-pass.

**Sprint arms on VAL 1 + 2 (two-pass; ds2+ds3 rescoring running, `rescore_t12.sh`):**
| Arm | AP@0.5 | Paired Δ vs real-only 100 ep |
|---|---|---|
| real-only 100 ep | 0.440 ± 0.001 | - |
| +10% calibrated v5 | 0.443 ± 0.013 | +0.002 ± 0.014 (1/3 up) |
| +25% calibrated v5 | 0.439 ± 0.006 | -0.001 ± 0.005 |
| +25% failure-targeted v5 | 0.436 ± 0.009 | -0.004 ± 0.010 |
| +25% hard-case v5 (1 seed) | 0.422 | -0.017 |
| +25% old v4 (1 seed) | 0.437 | -0.002 |
| + 25% real IM tissue (1 seed) | 0.440 | +0.000 |
| + 25% real SAM tissue (1 seed) | 0.435 | -0.005 |

**Annotation efficiency on VAL 1 + 2 (25% v5 from the same specimens):**
| Labelled specimens | Real-only | + synthetic | Paired Δ |
|---|---|---|---|
| callus 3 | 0.419 ± 0.012 | 0.419 ± 0.002 | -0.000 ± 0.012 |
| callus 9 | 0.396 ± 0.015 | 0.398 ± 0.004 | +0.001 ± 0.016 |
| callus 4 | 0.433 ± 0.008 | 0.415 ± 0.015 | -0.018 ± 0.007 (0/3 up) |
| mean 1 specimen | 0.416 | 0.411 | -0.006 |
| mean 2 specimens | 0.435 | 0.432 | -0.003 |
| 3 specimens | 0.440 | 0.439 | -0.001 |

**What changes under the team protocol:** the callus-3 synthetic gain (+0.016 on all 4 samples) came from VAL
callus 10 (0.375 -> 0.410) and disappears on VAL 1 + 2 (0.419 -> 0.419). No synthetic or extra-tissue arm beats
real-only on the team's val. The best model on the team's val is real-only 200 ep (or the 50% mesh mix, tied) with
ds2 + ds3 inference, 0.457-0.458; the "0.475" real-only 100 ep model is 0.440 / 0.446 there.

## Bottom line (all 4 VAL samples)
- **Final model unchanged:** real-only 0.475 ± 0.003. No synthetic mixture beats it when replicated.
- **The 10% result (0.482) was one favourable run:** seeds 0/1/2 = +0.010 / -0.006 / -0.009, mean -0.002 ± 0.010.
- **Synthetic data does not replace a labelled specimen:** one specimen + synthetic 0.439 < two real specimens 0.466.
- **One replicated gain:** callus 3 (the smallest labelled specimen, 4 crops): 0.402 -> 0.418, +0.016 ± 0.007,
  3/3 seeds up (small-cell recall 0.14 -> 0.18). Callus 4 goes the other way (-0.009 ± 0.005, 0/3 up), callus 9 flat.
- **Renderer realism improved a lot** (stock Cellpose 0.68 -> 0.42 vs real 0.17; distance to real 3.9 -> 0.7) but
  this did not turn into a segmentation gain on top of real data.

## 1. Final model (unchanged): real-only 100 ep, 18 crops, team two-pass
| | AP@0.5 | AP@0.75 | VAL 1+2 | Lenient AP@0.5 |
|---|---|---|---|---|
| real-only, 3 seeds | **0.475 ± 0.003** | 0.230 ± 0.002 | 0.440 ± 0.001 | 0.470 ± 0.007 |

## 2. 10% synthetic, per seed (repeatability test)
| Seed | Real-only | +10% synthetic | Difference | AP@0.75 real / +syn | Δ per VAL sample 1 / 2 / 6 / 10 |
|---|---|---|---|---|---|
| 0 | 0.472 | 0.482 | +0.010 | 0.229 / 0.231 | +0.032 / +0.003 / -0.002 / +0.006 |
| 1 | 0.474 | 0.469 | -0.006 | 0.232 / 0.230 | +0.004 / -0.007 / -0.006 / -0.010 |
| 2 | 0.478 | 0.469 | -0.009 | 0.229 / 0.227 | -0.005 / -0.013 / +0.008 / -0.016 |
| **Mean** | **0.475 ± 0.003** | **0.473 ± 0.008** | **-0.002 ± 0.010 (1/3 up)** | 0.230 / 0.230 | |

## 3. Low-dose synthetic on all 3 specimens (paired vs real-only)
| Arm | Seeds | AP@0.5 | AP@0.75 | VAL 1+2 | Lenient | Paired Δ |
|---|---|---|---|---|---|---|
| A real-only | 3 | 0.475 ± 0.003 | 0.230 | 0.440 | 0.470 | - |
| B 10% v5 calibrated | 3 | 0.473 ± 0.008 | 0.230 | 0.443 | 0.476 | -0.002 ± 0.010 (1/3 up) |
| C 25% v5 calibrated | 3 | 0.471 ± 0.002 | 0.226 | 0.439 | 0.473 | -0.004 ± 0.003 (0/3 up) |
| D 25% old v4 | 1 | 0.472 | 0.225 | 0.437 | 0.471 | +0.000 |
| H 25% hard-case v5 | 1 | 0.464 | 0.225 | 0.422 | 0.475 | -0.009 |
| T 25% failure-targeted v5 | 3 | 0.468 ± 0.005 | - | - | - | -0.007 ± 0.007 (0/3 up; section 8) |

## 4. Annotation efficiency (25% v5 calibrated on the SAME specimens; 3 paired seeds each)
| Labelled specimens | Real-only | + synthetic | Paired Δ | Seeds up |
|---|---|---|---|---|
| **callus 3** (4 crops) | 0.402 ± 0.007 | **0.418 ± 0.003** | **+0.016 ± 0.007** | **3/3** |
| callus 9 | 0.447 ± 0.008 | 0.447 ± 0.002 | -0.001 ± 0.010 | 1/3 |
| callus 4 | 0.462 ± 0.003 | 0.453 ± 0.007 | -0.009 ± 0.005 | 0/3 |
| callus 9 + 3 | 0.466 ± 0.007 | 0.468 ± 0.001 | +0.002 ± 0.008 | 2/3 |
| callus 9 + 4 | 0.461 ± 0.001 | 0.460 ± 0.011 | -0.001 ± 0.012 | 1/3 |
| callus 3 + 4 | 0.472 ± 0.002 | 0.471 ± 0.007 | -0.001 ± 0.008 | 2/3 |
| callus 9 + 3 + 4 | 0.475 ± 0.003 | 0.471 ± 0.002 | -0.004 ± 0.003 | 0/3 |
| **Mean, 1 specimen** | 0.437 (9) | 0.439 (9) | +0.002 | |
| **Mean, 2 specimens** | 0.466 (9) | 0.467 (9) | +0.000 | |
Callus 3 + synthetic: small-cell recall 0.14 -> 0.18, VAL callus 10 0.375 -> 0.410; lenient kit agrees (0.398 -> 0.426).

## 5. Synthetic realism (TRAIN only)
| Images | Stock cpsam_v2 AP@0.5 on own masks | Image-level distance to real | Cell-level distance |
|---|---|---|---|
| Real train crops | 0.171 | 0 | 0 |
| Old v4 (mesh slices) | 0.681 | 3.89 | 1.47 |
| Old v4 (on real masks) | 0.519 | 3.08 | 1.43 |
| **New v5 calibrated** | **0.422** | **0.70** | **0.92** |
| New v5 hard-case | 0.440 | 0.73 | 0.45 |

## 6. Where models fail on held-out TRAIN specimens (LOSO, train only; drove the failure-targeted set)
| Size | GT cells | Not found | of which missed / merged |
|---|---|---|---|
| small | 1,230 | 78% | 480 / 457 |
| medium | 3,582 | 42% | 943 / 501 |
| large | 232 | 17% | 34 / 2 |
Medium cells not found vs found: smaller (10k vs 14k px²), more elongated (ecc 0.91 vs 0.86), less convex,
flatter wall step (PolyT ridge -0.004 vs +0.004), less textured. Same picture as the VAL missed-cell study.

## 7. Both kits, earlier candidates (official two-pass / lenient)
| Candidate | Official | Lenient |
|---|---|---|
| real-only 100 ep (final) | 0.475 ± 0.003 | 0.470 ± 0.007 |
| two-stage mesh 100 -> real 100 | 0.475 ± 0.002 | 0.480 ± 0.005 |
| real + old mesh 50%, 200 ep | 0.473 ± 0.001 | 0.475 ± 0.006 |
| real-only 200 ep | 0.469 ± 0.006 | 0.464 ± 0.001 |

## 8. Failure-targeted arm per seed (T: 25% v5 with LOSO-missed cells over-sampled, same masks as C)
| Seed | Real-only | + targeted synthetic | Difference | vs C (25% calibrated, same seed) |
|---|---|---|---|---|
| 0 | 0.472 | 0.468 | -0.004 | -0.001 |
| 1 | 0.474 | 0.473 | -0.001 | +0.000 |
| 2 | 0.478 | 0.463 | -0.015 | -0.008 |
| **Mean** | **0.475 ± 0.003** | **0.468 ± 0.005** | **-0.007 ± 0.007 (0/3 up)** | -0.003 |
Seeds 0-1 come from identical backup runs on L40S (`sp_tgt25b_*`); the hold copies were stopped as duplicates.

## 9. Pending
| Arm | Where | Expected |
|---|---|---|
| Extra real tissue: callus + IM, + SAM, + IM & SAM (seed 0) | L40S | ~00:00-00:20 (nodule excluded: unusable masks/images) |
| Second H100 hold 1539999 | queued | Slurm estimate Tue 27 Oct: not usable before judging |

## 10. GPU access (for planning more runs)
| QOS | Partition | Max time | Our account (`nwiai_gpu`) |
|---|---|---|---|
| `short_gpu` | `gpu_partners` (idle L40S / H200 / RTX 6000 Pro / A10) | 2 h | yes (all sprint arms ran here; ~25 min per model) |
| `gpu` | `gpu` (A30, A100, H100, L40) | 4 days | yes, but the pool is capped at 12 GPUs for all users and is full (next start ~Tue 27 Oct) |
| `scavenger_gpu` | `gpu_partners` | 4 days, preemptable | no: pilot granted on request via hpc.ncsu.edu Contact Us |
| `p_<group>_gpu` | `gpu_partners` | varies, highest priority | no: partner program (purchased nodes) |
