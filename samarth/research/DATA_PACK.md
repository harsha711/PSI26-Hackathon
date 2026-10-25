# Team 4 data pack: every number we will show (Sun Oct 25, ~3:30 am)

One place for the presentation and the deliverables. All numbers are strict team AP@0.5 = TP / (TP + FP + FN) on whole 12,000² callus samples at native resolution unless stated. Sources: `research/RESULTS.md` (E-numbers), teammates' branches. Stock = Cellpose-SAM out of the box.

Data split (everyone):
- training callus 9, 3, 4 (+ 6, 10 for Adit);
- validation (VAL) callus 1, 2: every choice was made here;
- TEST callus 5, 7, 8, 11: scored once, after the pick was written down.

---

## 1. Headline: TEST (E31; one shot, 9 frozen models, pick pre-registered in E28)

| rank | model | who | VAL | **TEST** | VAL→TEST |
|---|---|---|---|---|---|
| 1 | **adit_v3**: Cellpose-DINO, fake → real, 4 scales + CLAHE + flips | Adit | 0.493 | **0.470** | −0.023 |
| 2 | combo_ens_tta: DINO + SAM averaged | Samarth (combo of Adit + Harsha) | 0.466 | 0.466 | 0.000 |
| 3 | adit_cpdino_real5_3scale: real only | Adit | 0.459 | 0.455 | −0.004 |
| 4 | combo_harsha3_tta | Samarth (Harsha's model, Adit's merge) | 0.468 | 0.451 | −0.017 |
| 5 | pratham_fr_real_e100_s2: real only, 3 seeds | Pratham | 0.448 | 0.449 | +0.001 |
| 6 | combo_harsha3 | Samarth | 0.459 | 0.444 | −0.015 |
| 7 | team4_cal_then_real_both_s0: calibrated fake → real | Harsha | 0.455 | 0.442 | −0.013 |
| 8 | samarth_v2: recipe v2 + merge + cleanup | Samarth | 0.435 | 0.409 | −0.026 |
| — | stock Cellpose-SAM | — | 0.150 | 0.173 | |

- **Predicted before TEST: 0.46–0.48. Got 0.470.** adit_v3 vs stock: strict ΔF1 CI [+0.308, +0.388].
- Ranks 1–2 are a statistical tie (0.004 apart). Say "top tier".
- **Winner's curse, as predicted:** the most VAL-tuned models dropped most; the least-tuned held.
- Per sample, adit_v3: callus 5 0.440 / 7 0.423 / **8 0.331 (hardest for every model)** / 11 0.600.
  - Callus 8: precision 81 % but only 36 % of cells found. The model "goes quiet" on small and medium cells; large cells are still 92 %.
- Test-time friendly forms (adit_v3 vs stock):
  - **2.7×** strict AP;
  - **F1 0.64 vs 0.30**;
  - precision 72 % vs 48 %;
  - recall 58 % vs 21 %.

## 2. Friendly metrics (VAL E30, TEST E32; job 12, whole images)

| metric | stock VAL | adit_v3 VAL | stock **TEST** | adit_v3 **TEST** |
|---|---|---|---|---|
| cell area found (cells found, weighted by area) | 30 % | **80 %** | 23 % | **77 %** |
| area the outline actually covers | 24 % | 72 % | 19 % | 70 % |
| giant cells found, count / area | 45 % / 29 % | **94 % / 94 %** | 31 % / 23 % | **87 % / 89 %** |
| RNA molecules put in the right cell | 20 % | 64 % | 21 % | 61 % (top 3 cards 60–62 %) |
| precision | 44 % | 77 % | 48 % | 72 % |
| F1 | 0.26 | 0.66 | 0.30 | 0.64 |

- TEST RNA in the right cell per sample, adit_v3 vs stock: callus 5 69 / 18 %, 7 55 / 16 %, 8 49 / 13 %, 11 78 / 39 %.
- TEST expert cell area by size small / medium / large = 1 / 43 / 56 % (VAL 1 / 45 / 54 %).
- **Specialty: giant cells.** 6 % of cells hold **54 % of the cell area**. Every top model has a dedicated zoomed-out pass for them; large-cell recall goes 45 % → 94 % (VAL), 31 % → 87 % (TEST).
- Small cells are the open problem: 24 % found on VAL, 38 % on TEST; 1 % of the area.

## 3. Robustness: never-trained conditions (E28)

| model | VAL | leaf (unseen tissue) | zoom ×0.67 | zoom ×1.5 | robustness |
|---|---|---|---|---|---|
| **adit_v3** | 0.493 | **0.367** | 0.447 | **0.471** | **0.429** |
| combo_ens_tta | 0.466 | 0.325 | **0.454** | 0.462 | 0.414 |
| adit_cpdino | 0.459 | 0.336 | 0.447 | 0.461 | 0.414 |
| samarth_v2 | 0.435 | 0.343 | 0.418 | 0.418 | 0.393 |
| Pratham | 0.448 | 0.336 | 0.392 | 0.440 | 0.389 |
| Harsha | 0.455 | 0.306 | 0.397 | 0.435 | 0.379 |
| stock | 0.150 | 0.248 | 0.137 | 0.159 | 0.181 |

- Leaf is ~0.13 below callus for every trained model; all still beat stock.
- The two-pass models (Harsha, Pratham) are the most size-fragile: a fixed 50,000 px² cutoff misfires when cells shrink.
- Sample-to-sample variation inside callus (0.33–0.60 on TEST) is as large as the callus → leaf gap.

## 4. Fake (synthetic) images: what we can claim

| claim | evidence | strength |
|---|---|---|
| **Fake images help most when labels are scarce** | Ours: 3 % annotation, 4 different picks, fake → real beats real only every time, mean **+0.030**, every CI > 0 (E22). **Pratham independently:** smallest specimen (callus 3, 4 crops) +0.016, 3/3 seeds | **strong, replicated by two people** |
| Fake images alone teach a lot | Zero real labels: 0.150 → 0.235 (Adit, GAN-refined) | strong |
| Realism matters | Adit: plain outlines 0.154 → calibrated generator 0.216 → + GAN refiner 0.235. Pratham: renderer distance to real 3.9 → 0.7 | strong |
| Order matters | Adit: fake → real 0.487 > real 0.481 > real → fake → real 0.479 > real → fake 0.414 | one run each |
| With plenty of labels, fake first is neutral | Ours +0.000 (E18), Pratham −0.002 ± 0.010, Adit +0.006, Harsha +0.024 mean over 3 seeds (one clearly) | consistent: "never hurts" |
| Fake images do not replace a labelled sample | Pratham: 1 sample + fake 0.439 < 2 real samples 0.466 | strong |

- Matching coincidence: learned-painter fake data alone (0.277) = 3 annotated crops (0.277) (E17).

## 5. How much annotation is needed (E15/E17)

| annotated | AP@0.5 VAL |
|---|---|
| 0 % (stock) | 0.150 |
| 0 %, self-training (model labels its own images, 2 rounds) | 0.221 |
| 3 % (3 crops) | 0.277 (0.284 mean over 4 picks) |
| 3 % + fake pretraining | 0.337 (0.314 mean) |
| ~11 % (9 crops) | 0.404 |
| 100 % (87 crops) | 0.401 |

- **A cliff between 3 % and ~10 %, then flat.** Labelling ~10 % gets nearly everything.
- Which 3 % you label matters more than fake pretraining (0.242–0.336 across picks).
- Self-training from a weak 3 % model hurts (0.277 → 0.258): its mistakes get taught as truth.
- → Future-work slide: human in the loop (see SLIDE_NOTES).

## 6. Our own pipeline ladder (VAL; E11–E16, E21)

| step | AP@0.5 |
|---|---|
| stock | 0.150 |
| fine-tuned, our first recipe | 0.341 |
| + training crops that include empty slide (recipe v2) | **0.401** (biggest single fix: cells drawn on background 415 → 100) |
| + multi-scale merge (2×/3×/6×) | 0.415 |
| + cleanup tuned on spare images (cellprob 1, drop isolated blobs) | **0.435** = samarth_v2 |

- Hand-built realism layers (rims, nuclei, optics…): none matters measurably. Every ablation is within noise (0.02).
- PolyT + DAPI: no gain for our recipe (0.435 vs 0.422) or for Adit. Harsha and Pratham train on both.
- Noise floor: ~0.02 AP between identical reruns. Every decision used paired bootstrap CIs on the strict metric.
- Bug we found and fixed in our own instrument: early CIs ignored cells drawn on background (E16).

## 7. Teammates' tracks
- **Adit:** Cellpose-DINO backbone; GAN refiner (pix2pix) for fake images; the 4-scale merge; the final model. ~40 settings tried on VAL (disclosed), so TEST is the honest number. An earlier discarded calibration saw VAL 1, 2 and TEST 5, 7 (disclosed; the weights are clean).
- **Harsha:**
  - calibrated renderer + two-stage training: seeds +0.038 / +0.031 / +0.003;
  - the two-pass giant-cell method every top model now uses;
  - his own frozen TEST on the VM: best 0.427, his scorer;
  - frontend.
- **Pratham:**
  - 3-seed real-only 0.475 ± 0.003 on 4 VAL samples (0.440 on 1+2);
  - the careful negative: low-dose synthetic doesn't help at full data;
  - the replicated small-specimen gain;
  - the realism metric;
  - failure analysis: missed medium cells are smaller, more elongated, with flatter walls.
- **Samarth:**
  - shared evaluation and model cards: 9 models on one ruler, strict CIs, pre-registered rules;
  - the 3 % replication;
  - the robustness suite (leaf + zoom);
  - the error/area/RNA analysis;
  - the combos;
  - the website.

## 8. Bonus track: serial-section alignment (Harsha)
- Task: re-stack 86 + 16 cut slices automatically; masks given, no ground truth.
- Result: alignment error vs blinded hand-clicked landmarks **121 → 15 µm (~1.6 cells)** and **113 → 18 µm**.
- Scramble test: 92 / 96 recovered within 1 cell; flips caught 47 / 48.
- Found an organizer data defect: section 41 holds several sections; it is auto-excluded.
- Found ~5 % sectioning compression in set 2 and offers a corrected stack.
- Honest rejection: piecewise refinement didn't beat rigid.
- Write-up: Harsha's local `bonus_summary.html` (real images; NC State only, never on GitHub).

## 9. Figures we have

| figure | where | real images? |
|---|---|---|
| ablation, background, lowdata, models, multiscale, recipe charts | `figures/fig_*.png` (local; `make_figs.py` to refresh with jobs 9–12) | no |
| outline overlays (7 VAL windows × 12 models), random galleries, `fig_outline_quality.png` | Hazel `runs/psi_samarth/v3/overlays` (102.5 MB): VAL in `val/`, `gallery/`; TEST in `test/`, `gallery_test/`, `figs/*_test.png` | **yes** |
| Adit: side_by_side(_calibrated), crops, thumbs, test_ap_bars, synthetic_montage | branch `synthetic-pipeline/results/` | some yes |
| Pratham: annotation_efficiency.png, realism contact sheets | branch `pratham: ncpsi_eval/review/figs/` | sheets yes |
| Harsha bonus: side views, flip GIFs, landmark_errors.png, robustness.png | his laptop `LOCALONLY_bonus/` (charts are number-only) | side views yes |
| website (Cell Studio) | `web/` (being built) | yes |

- **Open question for organizers:** may real-image pictures appear on slides shown to the Zoom audience? The rule says no sharing outside NC State. Number-only charts are always safe.

## 10. Still to come
- Download `runs/psi_samarth/v3/overlays` → `web/scripts/import_overlays.py` for the website.
- Refresh `figures/make_figs.py` with jobs 9–12 (TEST bar chart, robustness, area-by-size).
