# Wallflower

**Teaching a computer to outline plant cells it can barely see, using fake microscope images.**

Team 4 · PSI Hackathon 2026, Advanced Track (NC State)

![Wallflower vs stock Cellpose on the same image](docs/readme/app_compare.jpg)

> **NC State only.** This work builds on unpublished organizer data. Please don't share it outside NC State.

## The problem

Scientists can now see which genes are active at each spot in a plant tissue, but only if every cell is outlined
first. By hand that takes about **19 hours per image**. The standard tool, Cellpose, finds only **1 in 5 cells**
here, because the stain lights up the inside of cells, not the walls between them.

## The idea

We have 3D scans of plant tissue where every cell is already known. Slice one at a random angle and you get a perfect
answer key for free. Paint a realistic microscope image onto that slice, and you have training data nobody had to draw:
**500 image pairs in 40 seconds.**

![How we make fake training images](docs/readme/slide_fakes.jpg)

## Did it work?

Yes. Fake images help most when hand-drawn examples are scarce: **+57%** with no real examples and **+11%** with 3% of
cells drawn. Once every cell is drawn, they add little.

![Did the fakes help?](docs/readme/slide_did_it_help.jpg)

On four samples we locked away on day 1 and scored once, Wallflower scores **2.7× stock Cellpose**. It finds 58% of
cells instead of 21%, and puts 61% of RNA molecules in the right cell instead of 21%.

![Result on the 4 locked samples](docs/readme/slide_result.jpg)

## The app

A website to try it yourself. It runs on your laptop, and without a server it replays saved runs.

| | |
|---|---|
| ![Segment](docs/readme/app_segment.jpg) **Segment**: outline cells in a real image | ![Generate](docs/readme/app_make.jpg) **Generate**: slice the 3D tissue and paint a fake |
| ![Compare](docs/readme/app_compare.jpg) **Compare**: drag a line between any two models | ![Results](docs/readme/app_results.jpg) **Results**: every number in one place |

```bash
cd website/web
npm install && npm run dev        # → http://localhost:5173  (Node 20+)
```

The badge says **Recorded run** in this mode. To outline your own images, see [website/DEMO.md](website/DEMO.md).

## What we learned

1. **Real examples come first.** A few hand-drawn cells take the score from 0.15 to 0.40. Drawing about 1 in 10 cells
   scores the same as drawing all of them.
2. **Fakes are a free head start**, not a replacement for real examples.
3. **Realism has to be learned.** Tuning fakes to match image statistics alone made them worse. A GAN that learned
   real texture made them better.

Limits: small cells are still hard (38% found); a classifier can still tell our fakes from real ones; we tested on 4
samples from one lab.

---

<details>
<summary><b>Full results table</b></summary>

Score is AP@0.5, a strict metric (0.47 ≈ F1 0.64); see [how we score](RESULTS.md#0-how-we-score-and-why-our-numbers-look-low).
Models were chosen on callus 1 and 2 and tested once on callus 5, 7, 8 and 11. We wrote down a prediction (0.46–0.48)
before opening the test.

| Model | AP@0.5 | F1@0.5 | AP@0.75 | precision | recall |
|---|---|---|---|---|---|
| Stock Cellpose-SAM | 0.173 | 0.295 | 0.076 | 0.475 | 0.214 |
| Cellpose-DINO, real labels only | 0.455 | 0.625 | 0.213 | 0.696 | 0.567 |
| **Wallflower** (synthetic → real) | **0.470** | **0.639** | **0.228** | **0.716** | **0.578** |

| | Stock | Wallflower |
|---|---|---|
| Cells found | 21 % | **58 %** |
| Tissue area found | 23 % | **77 %** |
| Large cells found (they hold 56 % of the tissue) | 31 % | **87 %** |
| RNA molecules assigned to the right cell | 21 % | **61 %** |
| Hardest sample (callus 8), AP@0.5 | 0.079 | **0.331** |

Beyond callus: on leaf, which no model trained on, Wallflower scores 0.367 vs 0.248 for stock. Every model, validation
score and per-sample result is in [RESULTS.md](RESULTS.md); every experiment is in
[evaluation/EXPERIMENT_LOG.md](evaluation/EXPERIMENT_LOG.md).

</details>

<details>
<summary><b>Run the model, score a model, make the charts</b></summary>

**Outline cells** (needs the 1.2 GB weights from the team's Google Drive; Python ≥ 3.11, Cellpose 4.2.1.1):

```bash
cd pipeline/final_model
python predict.py --polyt callus_<n>_polyt.tif --out callus_<n>_pred.tif
```

**Score a model:** write a model card ([evaluation/final_candidates/README.md](evaluation/final_candidates/README.md))
and run `evaluation/job9.py`. Seeds are fixed; the split is in `pipeline/splits.json`.

**Charts:** `python figures/make_story_figs.py`.

</details>

<details>
<summary><b>What's in this repository</b></summary>

| Folder | What's in it |
|---|---|
| [`pipeline/`](pipeline/) | 3D slicing, the fake-image generator, GAN refiner, training, and the final model |
| [`evaluation/`](evaluation/) | The shared scorer behind every number, model cards, and the experiment log |
| [`website/`](website/) | The Wallflower site and its server |
| [`experiments/`](experiments/) | Generator calibration, two-stage training, and the labels study |
| [`figures/`](figures/) | Number-only charts and the script that makes them |
| [`bonus_alignment/`](bonus_alignment/) | Bonus track: re-stacking 86 + 16 cut slices into 3D (landmark error 121 → 15 µm) |
| [`RESULTS.md`](RESULTS.md) | Every number, with its source |

</details>

## Team

| | Contribution |
|---|---|
| **Adit** | Cellpose-DINO backbone, calibrated generator and GAN refiner, multi-zoom inference, Wallflower |
| **Harsha** | Mesh slicing and renderers, calibration, synthetic → real two-stage training, giant-cell pass, bonus alignment, 3D frontend |
| **Pratham** | Baselines, controlled synthetic-dose study, annotation curve, failure analysis, leaf experiment |
| **Samarth** | Shared scorer and model cards, 3 % study, robustness suite, area and RNA analysis, website |
