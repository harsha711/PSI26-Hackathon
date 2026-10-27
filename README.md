# Wallflower: finding plant cells whose walls don't show

**Team 4 · PSI Hackathon 2026, Advanced Track (NC State)**

Spatial transcriptomics tells you which genes are active where, but only if every cell is outlined. In plant callus
imaged with PolyT (RNA) and DAPI (DNA), the cell walls are not stained, and cell sizes span about 100×. Out of the box,
Cellpose finds only 9–33 % of the cells.

We built **Wallflower**, a Cellpose model trained on synthetic microscopy images cut from 3D plant tissue, then
fine-tuned on a few real outlines. On four callus samples nobody had seen, it scores **2.7× stock Cellpose**.

> **NC State only.** This repository builds on unpublished organizer data. Do not share it outside NC State or use it
> beyond this event. No real-image pictures are stored here; charts are number-only.

![Final test: Wallflower vs stock Cellpose](figures/story_5_test.png)

## Contents

1. [The idea](#the-idea)
2. [What we learned](#what-we-learned)
3. [Result](#result)
4. [What a biologist gets](#what-a-biologist-gets)
5. [Limits](#limits)
6. [Quickstart](#quickstart)
7. [Repository map](#repository-map)
8. [Team](#team)

## The idea

Hand-outlining cells is the slow part. But labelled 3D meshes of plant tissue already exist: cut one at any position and
angle and you get a 2D map of cell outlines that is **correct by construction**. We paint PolyT and DAPI onto those cuts
(500 image pairs in 40 seconds), pretrain Cellpose on them, then fine-tune on a few real outlines.

```
3D labelled mesh ──cut at random angles──► exact 2D cell outlines
        │
        ▼
renderer: cytoplasm, vacuoles, walls, nuclei → blur → camera noise
calibrated to real image statistics, refined by a GAN (pix2pix)
        │
        ▼
synthetic PolyT/DAPI + outlines ──pretrain──► Cellpose-DINO ──fine-tune on real crops──► Wallflower
        │
        ▼
multi-zoom inference (2×–6×, extra pass for giant cells)
```

## What we learned

Scores are AP@0.5, a strict metric (AP 0.47 ≈ F1 0.64); see [How we score](RESULTS.md#0-how-we-score-and-why-our-numbers-look-low).
The data split was fixed on day 1: models were chosen on callus 1 and 2, and tested once on callus 5, 7, 8 and 11.

1. **A few real labels set a high bar.** 87 hand-outlined crops took Cellpose from 0.150 to 0.385. Synthetic images
   alone reached 0.236, and mixing them into real training never beat real alone.
2. **We made the synthetic images measurably realistic.** We rendered 2,361 settings and kept the 300 whose image
   statistics fall inside real ranges. Stock Cellpose now finds them as hard as real images (0.12–0.19 vs 0.16).
   A GAN then learns the texture our renderer misses: 0.216 → 0.235 with zero real labels.
3. **Order matters: synthetic first, then real.** With the same 87 crops and seed, synthetic pretraining took the score
   from 0.402 to 0.438. Training longer doesn't explain it (0.400). Over 5 seeds the gain averages +0.018.
4. **Synthetic pays most when labels are scarce.** With 3 % of cells outlined, pretraining adds +0.030 (4 of 4 random
   picks). With every cell outlined, the gain on the final test is only +0.002.
5. **You can annotate far less.** 11 % of cells outlined scored the same as all of them (0.404 vs 0.401).
6. **Even zero labels beat stock.** Synthetic images plus other organs' labelled cells reach 0.295, about 2× stock.

![Labels vs score](figures/story_4_labels.png)

## Result

**Final test: 4 unseen callus samples, scored once.** We wrote down the pick and a prediction (0.46–0.48) before
opening the test. All 8 of the team's frozen models beat stock.

| Model | AP@0.5 | F1@0.5 | AP@0.75 | precision | recall |
|---|---|---|---|---|---|
| Stock Cellpose-SAM | 0.173 | 0.295 | 0.076 | 0.475 | 0.214 |
| Cellpose-DINO, real labels only | 0.455 | 0.625 | 0.213 | 0.696 | 0.567 |
| **Wallflower** (synthetic → real) | **0.470** | **0.639** | **0.228** | **0.716** | **0.578** |

All 9 models, the validation scores and the per-sample results are in [RESULTS.md](RESULTS.md).

**It holds up beyond callus.** On leaf, which no model trained on, Wallflower scores 0.367 vs 0.248 for stock, and about
3× stock on images zoomed in or out. The same recipe lifts other organs: inflorescence meristem 0.205 → 0.527, callus
DAPI 0.119 → 0.287, leaf PolyT 0.075 → 0.191. On nodule, which has a cell-wall stain, stock already scores 0.893 and
fine-tuning made it worse, so stock stays.

## What a biologist gets

On the final test, Wallflower vs stock:

| | Stock | Wallflower |
|---|---|---|
| Cells found | 21 % | **58 %** |
| Tissue area found | 23 % | **77 %** |
| Large cells found (they hold 56 % of the tissue) | 31 % | **87 %** |
| RNA molecules assigned to the right cell | 21 % | **61 %** |
| Hardest sample (callus 8), AP@0.5 | 0.079 | **0.331** |

Getting RNA into the right cell is what makes gene counts per cell trustworthy.

![What a biologist gets](figures/story_6_biology.png)

## Limits

- **Small cells** are the weak spot: only 38 % found, often merged with a neighbour.
- A classifier can still tell our synthetic images from real ones (AUC 0.90).
- 2 validation and 4 test samples, all callus, from one lab.
- Some expert masks began as Cellpose output (organizer README), which may flatter Cellpose.
- Pixel size (0.108 µm) and section thickness (10 µm) are estimates; the files don't record them.

**What didn't help:** transcript density as an extra input, adding DAPI to PolyT (within seed noise), switching off any
single paint layer, and diffusion refinement (over-smoothed).

**Next (a proposal, not yet run):** put the biologist in the loop. Start from the synthetic-pretrained model, label 3 %,
let the model draft the next 7 %, and have the biologist correct instead of draw. Our data suggests about 10 % of the
effort gives full-annotation quality.

## Quickstart

**Outline cells in an image** (needs the 1.2 GB weights from the team's Google Drive; Python ≥ 3.11, Cellpose 4.2.1.1):

```bash
cd pipeline/final_model
python predict.py --polyt callus_<n>_polyt.tif --out callus_<n>_pred.tif
```

**Run the website** (Segment, Generate, Compare, Results, Story; Node 20+):

```bash
cd website/web
npm install && npm run dev        # → http://localhost:5173
```

Without the server it replays saved runs (the badge says **Recorded run**). For the live mode, which outlines your own
images and cuts the 3D callus anywhere, see [website/DEMO.md](website/DEMO.md).

**Score a model:** write a model card ([evaluation/final_candidates/README.md](evaluation/final_candidates/README.md)) and
run `evaluation/job9.py`. A card that doesn't reproduce its validation number within 0.01 is flagged. Seeds are fixed;
the split is in `pipeline/splits.json`.

**Charts:** `python figures/make_story_figs.py`.

## Repository map

| Folder | What's in it |
|---|---|
| [`pipeline/`](pipeline/) | The code behind Wallflower: 3D slicing, calibrated generator, GAN refiner, training, and the final model (`final_model/`) |
| [`evaluation/`](evaluation/) | The shared scorer behind every number, model cards, and the full experiment log (`EXPERIMENT_LOG.md`, E01–E32) |
| [`website/`](website/) | The Wallflower site and its server |
| [`experiments/`](experiments/) | Renderer calibration and two-stage training; the synthetic-dose and labels study |
| [`figures/`](figures/) | Number-only charts and the script that makes them |
| [`bonus_alignment/`](bonus_alignment/) | Bonus track: re-stacking serial sections |
| [`RESULTS.md`](RESULTS.md) | Every number, in story order, with its source |

**Bonus track:** we put 86 + 16 cut slices back into two 3D stacks with no manual work. Against landmarks a teammate
clicked blind, the error drops from 121 to 15 µm (about 1.6 cells), and we found a defective slice in the organizers'
data. See [bonus_alignment/](bonus_alignment/).

## Team

| | Contribution |
|---|---|
| **Adit** | Cellpose-DINO backbone, calibrated generator and GAN refiner, multi-zoom inference, Wallflower |
| **Harsha** | Mesh slicing and renderers, calibration, synthetic → real two-stage training, giant-cell pass, bonus alignment, 3D frontend |
| **Pratham** | Baselines, controlled synthetic-dose study, annotation curve, failure analysis, leaf experiment |
| **Samarth** | Shared scorer and model cards, 3 % study, robustness suite, area and RNA analysis, website |

Compute: team VMs (T4), Hazel (L40S), Brev A100, H100, AWS.
