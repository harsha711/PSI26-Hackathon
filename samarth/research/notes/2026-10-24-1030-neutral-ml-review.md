# Neutral ML review (2026-10-24 ~10:30)

Independent read of RESULTS E01–E08, FINDINGS, DIRECTIONS, BACKLOG, AGENTS §1–5, Adit's `team_arms/runs/*/summary.json`, Harsha's `train_arms.py` / `evalkit.py` / PLAYBOOK. I did not look at TEST (5, 7, 8, 11).

I also ran three read-only measurements on the Mac against the local masks: callus_9 (DEV) and callus_1 (VAL, ground truth only, no tuning). The scripts are in the session scratchpad, and no code in the repo changed.

**Short version.** The biggest lever nobody is pulling is **false positives on empty background**, not realism and not small cells. A free, label-free post-filter built on a biological fact ("plant cells always touch their neighbours") plus inference-setting tuning could plausibly add +0.03–0.10 AP to *every* arm. That gain would be largest for the synthetic-only arms. The cheapest test is CPU-only re-scoring of predictions that already exist.

---

## 1. Patterns in the facts that the team may be missing

### 1a. AP is limited by precision. Recall is nearly constant across real-trained models.
With the team metric AP = TP/(TP+FP+FN), precision can be backed out as P = 1 / (1/AP − 1/R + 1). From Adit's summaries (VAL 1+2, 3×):

| arm | AP@0.5 | recall | implied precision |
|---|---|---|---|
| real-only, seeds 0/1/2 | 0.388 / 0.371 / 0.380 | 0.446 / 0.442 / 0.449 | 0.75 / 0.70 / 0.71 |
| synth-pretrain → real, seeds 0/1/2 | 0.404 / 0.369 / 0.393 | 0.461 / 0.452 / 0.463 | 0.76 / 0.67 / 0.72 |
| synth + real 50/50 | 0.366 | 0.458 | 0.65 |
| synth-only (calibrated) | 0.216 | 0.364 | **0.35** |
| synth-only (naive) | 0.154 | 0.204 | 0.39 |
| real-only at 6× | 0.309 | 0.324 | 0.87 |

- **Seed noise is precision noise.** Recall spans just 0.442–0.449 over three seeds, while precision spans 0.70–0.75. Whatever makes ±0.01 AP of noise is the model's habit of inventing extra objects, not its ability to find cells.
- **Pretraining on synthetic data raises recall in all 3 of 3 paired seeds** (+0.015, +0.010, +0.014; medium-cell recall +0.02, large +0.01–0.02). In AP that gain disappears under the precision noise, which is why the AP difference is "n.s., p = 0.25". A sign test on 3 of 3 gives only p = 0.125, so this is a lead, not a result. Still, recall is the cleaner thing to read for "does synthetic data teach the model to find cells?".
- **Synthetic-only models fail mainly on precision.** The calibrated synthetic-only model finds 82 % as many cells as real-only (0.364 vs 0.446), but about 2 of every 3 of its predictions are wrong. Give it real-only's precision (0.72) and the same recall would score **AP ≈ 0.33 instead of 0.22**. Our ft_d2 behaves the same way: estimated recall ~0.38, implied P ~0.50. At P 0.72 it would score ~0.33.
- Our ft_real: at the team's recall of 0.45, AP 0.341 implies **P ≈ 0.58** (team ≈ 0.72). E08 found the same gap. Closing precision alone would take ft_real to ~0.38 with no retraining.
- By size bin (real-only, seed 0): implied precision is small 0.42, medium 0.75, large 0.84. **About 58 % of predicted objects under 5,000 native px² match nothing.** The small bin is mostly a source of false positives.

### 1b. The annotation is complete. The "unannotated" area is empty background, not unlabelled cells. (New measurement.)
I measured coverage at 1/8 scale on the local masks:
- Inside the filled outline of the annotated region, **99.5 % (callus_9) and 99.8 % (callus_1) of the area is annotated**. There are a handful of holes larger than 5,000 px² (6 in callus_9, 2 in callus_1).
- Visual check of crops outside that region (scratchpad `crops.png`): it is slide background with bright round debris specks (callus_1) or mottled glow (callus_9). It has no cells.
- **100 % of ground-truth cells touch another annotated cell** within ~7 native px (callus_9: 1,885 of 1,885; callus_1: 1,238 of 1,238). Plant cells share walls, so an isolated predicted object is almost never a real cell.

What this means:
- E08's mechanism needs rewording. Our ft_real does produce extra predictions "outside the annotation", but those land on **background and debris**, so they are genuine errors, not correct cells someone forgot to draw. The fix is the same (show the model empty background). The interpretation differs, though:
  - The **ignore-rule AP flatters** models that hallucinate on background. Don't present it as the "fairer" number.
  - **"Mixing hurts because synthetic tiles label every cell while real annotation is partial" is not supported**, at least for callus_9 and callus_1. Both are close to fully annotated. (Callus_2, 3 and 4 are on Hazel only; the same 10-line check should run there.)
- It also explains why synthetic-only precision is so low. Our synthetic tiles must be ≥ 80 % tissue, and our real tiles ≥ 90 % annotated. **Neither ever shows the model empty slide, debris or the tissue edge.** Harsha's 512-px crops only need 20 % annotation, so they include background. That is the likeliest reason his real-only precision is 0.72 against our 0.58.

### 1c. Medium cells dominate the missed cells. Small cells are a minor lever for AP.
Counts by size bin (native px²):

| sample | cells | small < 5k | medium | large > 100k | share of area, small / medium / large |
|---|---|---|---|---|---|
| callus_9 (DEV) | 1,885 | 369 (20 %) | 1,403 (74 %) | 113 (6 %) | 2 / 36 / 62 % |
| callus_1 (VAL) | 1,240 | 128 (**10 %**) | 1,039 (**84 %**) | 73 (6 %) | 1 / 48 / 51 % |

- In callus_1, real-only misses about 560 medium cells (recall 0.46) and about 110 small ones.
- **Ceiling for the small-cell work** (fusion with ft_d2's small cells, job 5's size-matched set): taking small recall from 0.15 to 0.22 on ~12 % of VAL ground truth adds ~0.008 of ground truth as true positives, i.e. **≈ +0.006–0.009 AP before any added false positives**. That is below the ±0.01 seed noise, so 2 VAL samples cannot detect it. Small-bin predictions are already 58 % wrong, so a small-cell donor may even subtract.
- By contrast, +0.05 recall on medium cells is worth ≈ +0.03 AP.
- **Recall at IoU 0.75 is about half of recall at IoU 0.5** (0.26 vs 0.45). Many matches are borderline. A diagnostic of the misses (are they merged with a neighbour, split in two, or near-misses with IoU 0.3–0.5?) would show which fix to try: flow threshold, scale or boundary convention.

### 1d. Other patterns
- **6× is high-precision (0.87), 3× is high-recall.** The 3×+6× merge (+0.015) uses this only crudely. A merge that keeps a 3× cell only if it doesn't conflict with a confident 6× cell could also use the precision side.
- **DAPI adds nothing measurable:** stock 0.160 vs 0.150; team mix both channels 0.363 vs PolyT 0.366. Nuclei are visible in only 4–7 % of cells. Don't spend time on DAPI-based supervision.
- **Processing groups:** VAL is all group B, whose masks are probably Cellpose output that was then hand-edited. Real-label arms learn that boundary convention; mesh-sliced synthetic labels don't. Part of the synthetic → real gap, especially at AP@0.75 (ft_d2 0.100 vs ft_real 0.172), may be convention mismatch rather than failure to find cells. Say so on the slides.
- **ft_d2 is not annotation-free.** Its painter learned from real DEV (image, *manual mask*) pairs. The cleanest zero-label number we have is Adit's synthetic-only 0.216 (calibrated on DEV image statistics, mesh masks only).
- **Leakage trap for transcripts:** the `_filtered` transcript files are defined as "under the masks". Never use them at inference. Use only the raw files.

---

## 2. Non-manual ways to improve, ranked by (gain × probability) / cost

Gains are VAL AP@0.5, team metric. Every idea here is inference-only or needs no labels unless noted.

| # | idea | expected gain | P(works) | cost | why I believe it |
|---|---|---|---|---|---|
| **1** | **Biology-prior false-positive filter on predictions.** (a) drop objects with no predicted neighbour within ~10 px at 3× (GT: 100 % touch a neighbour); (b) drop objects under ~600 native px² (GT minimum on DEV = 576); (c) optional tissue mask from heavily smoothed PolyT with the mosaic zero-padding excluded, or from **raw** transcript density | +0.03–0.05 real arms; **+0.05–0.12 synthetic-only arms** | 0.7 | 1–2 h code, CPU. Design on callus_9 (DEV, local); re-score saved VAL predictions of every arm in one CPU job | §1a precision math; ignore-gap 0.05 for ft_real; §1b background facts. No labels used. Also the strongest "uses biology and transcripts" slide |
| **2** | **Inference-setting sweep** (never tuned in `cp.py`): `cellprob_threshold` {0, 1, 2}, `flow_threshold` {0.4, 0.6}, `min_size`, `augment=True` (flip test-time augmentation). Pick on VAL with a pre-registered rule | +0.01–0.04 | 0.6 | 1 GPU job ~45–60 min, models already exist | Default cellprob 0 is permissive and our problem is FPs. Partly overlaps with #1, so run them together |
| **3** | **Background in training:** add real *empty-background* crops (mask = all zero, free and label-free; needs `min_train_masks=0`) and/or synthetic debris-on-background tiles; relax the ≥ 80 %/≥ 90 % tissue filters | +0.02–0.05 synthetic arms | 0.5 | small code change + 1 job | Treats the cause behind #1. Harsha's ≥ 20 % crops have P 0.72 vs our 0.58 |
| **4** | **Annotation-free self-training (pseudo-labels).** Best zero-label model (synthetic-only + #1 filter) predicts on DEV and SPARE images *with their masks withheld*. Keep cells that agree across 2 scales and a flip (IoU > 0.8) and pass the contact filter, use only tiles where kept cells cover most of the tissue, fine-tune, optionally repeat once | +0.03–0.08 over synthetic-only | 0.4 | ~2 h code + 1 job | Classic noisy-student. Risk: dropped cells become "background" in training, which the coverage-dense tile rule limits. The most important non-synthetic, non-manual route |
| **5** | **Label-free painter:** retrain the D2 pix2pix on (real image, *stock-Cellpose or pseudo-label mask*) pairs instead of manual masks, then repeat ft_d2 | keeps ~0.25+ with zero labels | 0.5 | 1 job (~60 min), code reuse | Makes the D2 headline honest for the no-annotation claim. Pix2pix learns appearance from walls, so imperfect masks may be fine |
| **6** | **Label budget curve with pretraining, not mixing:** 10 % / 25 % real strips, real-only vs synthetic-pretrain → real (job4_lowdata currently uses 1:1 *mix*, which has hurt every time) | the "fewer annotations" story | 0.4 | swap the arm type; 1 job | Adit: pretraining gives +recall 3/3. The literature's gains are largest at low label counts |
| 7 | **Seed ensemble / flow averaging** (3 seeds of real-only and pretrain already exist on Adit's H100) + flip augmentation | +0.01–0.03 | 0.5 | inference only, ~30 min | Seed noise is precision noise; averaging flows smooths spurious objects |
| 8 | **Miss decomposition** (diagnostic): for missed medium cells, classify as merge / split / near-miss IoU 0.3–0.5 / no prediction | 0 directly; decides between flow threshold, 2×, boundary convention | 0.9 | 30 min CPU on saved predictions | 84 % of VAL cells are medium |
| 9 | **PlantSeg zero-shot** (plant-specific boundary model + watershed) on PolyT as a label-free comparison | unknown, likely below fine-tuned | 0.25 | 2–3 h | Rubric credit for "existing tools". Domain gap (confocal wall stain vs PolyT rim) |
| 10 | **Transcripts as a label-free quality score** (raw-transcript fraction inside predicted cells, density contrast across predicted walls), validated by whether it ranks VAL models like AP does | story/rigor; enables label-free model choice | 0.4 | 1–2 h CPU | Good "uses MERFISH" slide; the same density map feeds #1c |
| low | size-based fusion, job 5 size-matched cells | ≤ +0.01 (ceiling §1c) | — | already built | can't be detected with 2 VAL samples |
| low | more realism layers (3D slab, microscope simulators), DAPI supervision | small | — | 3–4 h | DAPI shows no signal; realism already took synthetic from 0.168 to 0.277, and the remaining gap is mostly precision |
| skip | Baysor/Proseg transcript segmentation; TTA normalization tricks; "click 20 cells" | — | — | needs user time / heavy installs | Active annotation conflicts with the scarce-clicks constraint. Cellpose 2.0 human-in-the-loop is the known reference if asked |

**Suggested schedule.** Today, run #1 + #2 + #8 as one CPU+GPU inference job on all saved models. Then run #3 and #5 in parallel (2 jobs), then #4 seeded from the best zero-label model plus filter. Run #6 if a slot is free. Freeze by ~09:00 Sunday with a written pick rule.

---

## 3. Weakest current conclusions

1. **"Small cells are the bottleneck."** True for recall per cell, wrong for the score. Small cells are 10 % of callus_1 ground truth, and the measurable ceiling of small-cell work is below seed noise (§1c).
2. **E08: "the FPs are correct cells in unannotated tissue" / "mixing hurts is confounded by partial annotation".** On callus_9 and callus_1 the annotation is ~99.5 % complete inside the tissue. The extra predictions sit on background and debris. The ignore-rule AP therefore rewards real errors. Verify on callus_2, 3 and 4 (Hazel, CPU, minutes).
3. **"Synthetic pretraining doesn't help (n.s.)".** In AP, yes. In recall it is 3 of 3 positive, hidden by precision noise. Read recall (or AP after filter #1, which should shrink the noise) before concluding.
4. **"ft_d2 = synthetic-only, best small-cell model."** It used manual masks through the painter. Small recall 0.22 comes with low small-bin precision (callus_2 overall P 0.55), so the "best" claim needs its small-bin precision next to it.
5. **The recipe-gap story** (tile selection + LR). Plausible, but the mechanism is "never saw background", which a post-filter tests in minutes without retraining.

**The single cheapest experiment that would most change the plan:** re-score the **already saved VAL predictions** of stock, ft_real, ft_d2, ft_synth and the mixes (plus Adit's arms if their prediction TIFFs are reachable). Do it with and without the pre-registered contact + minimum-size filter (rule fixed on callus_9 DEV first), on CPU, with no training. It needs ~1 h to write and one CPU job.
- If synthetic-only arms gain clearly more than ft_real (for example ft_d2 goes from 0.28 to above 0.32 while ft_real goes from 0.34 to ~0.38), then the synthetic → real gap is mostly "never saw background", not appearance. The plan then becomes: background tiles + pseudo-labels, and stop polishing realism and small cells.
- If nothing moves, precision isn't the background, and the miss decomposition (#8) becomes the priority.

---

## 4. What the final story could be (for judges)

"Plant callus is hard for Cellpose because the cells span 100× in size and the stains don't mark walls. Stock Cellpose-SAM scores 0.15. We built a pipeline that slices real 3D plant meshes into thousands of labelled cell layouts and paints them as DAPI/PolyT images, first with hand-built biology layers and then with a learned painter. With *no real labels*, realism decides everything: a naive painter gives nothing (0.15), a calibrated one gives 0.22, a learned painter 0.28. We then found that most remaining errors are not missed cells but cells invented on empty slide and debris. A label-free rule taken straight from plant biology (cells in tissue always share walls), plus [raw-transcript tissue maps], removes them and lifts every model, the synthetic ones most [numbers pending]. Real annotations still win (≈ 0.38–0.40). Pretraining on synthetic data finds slightly more cells in every seed, but we can't yet show it beats real-only on our 2 validation samples. What we *can* say is how far a biologist gets with zero manual annotation, and which ingredients got them there."

Limits to state:
- VAL is only 2 samples, both from processing group B (likely hand-edited Cellpose masks).
- TEST was scored once.
- The learned painter saw manual masks unless the label-free version (#5) is run.
- Small-cell gains are below what 2 samples can detect.
