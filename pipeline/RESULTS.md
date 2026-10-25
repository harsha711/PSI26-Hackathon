# Final results: callus PolyT (team split)

Final candidate **adit_v3**: Cellpose-DINO pretrained on GAN-refined synthetic images, then fine-tuned on real ones.
**Validation AP@0.5 = 0.487** (stock Cellpose: 0.150). The package, card and `predict.py` are in `final_model/`;
the weights are on the team VM at `/tmp/psi26_models/adit_v3.zip`.

## Data split (team split, no leakage)
| role | callus samples | used for |
|---|---|---|
| dev | 9, 3, 4 | real training crops; generator calibration; GAN-refiner training pairs |
| train_extra | 6, 10 | real training crops |
| validation | 1, 2 | every choice we made (model, scales, thresholds, merge rules) |
| test | 5, 7, 8, 11 | scored once by the team on Hazel; never used by us |

(The README's split table is from an earlier phase and is superseded by this one.)

## Metric
- **AP@0.5 = TP / (TP + FP + FN)**: Cellpose `average_precision` (team `evalkit`). A predicted cell is a TP if it
  overlaps a ground-truth cell with IoU >= 0.5 (one-to-one matching).
- Scored at **native resolution** on **whole 12,000 x 12,000 samples** (2,321 cells in validation 1 + 2), with counts
  pooled over samples. AP@0.75 is the same at IoU >= 0.75.
- Size bins (native px^2): small < 5,000, medium 5,000-100,000, large >= 100,000.
- AP is stricter than the more familiar numbers. For the same predictions:
  - F1 = 2·AP / (1 + AP)
  - precision = TP / (TP + FP)
  - recall = TP / (TP + FN)

| validation 1 + 2 | TP | FP | FN | **AP@0.5** | F1 | precision | recall | AP@0.75 |
|---|---|---|---|---|---|---|---|---|
| stock Cellpose-SAM (3x) | 426 | 524 | 1,895 | **0.150** | 0.26 | 0.45 | 0.18 | 0.08 |
| stock Cellpose-SAM (6x) | 327 | 91 | 1,994 | 0.136 | 0.24 | **0.78** | 0.14 | - |
| **adit_v3** | 1,319 | 387 | 1,002 | **0.487** | 0.66 | 0.77 | 0.57 | 0.235 |

## Why stock Cellpose scores only 0.15 here
1. **Low recall, not wrong cells.** Stock finds only 18% of the cells. The cells it does output are often right (precision
   0.45-0.78).
2. **The stain hides cell borders.** PolyT marks cytoplasm and RNA, not cell walls. Neighbouring cells blend together,
   and large dark vacuoles make one cell look like a ring or several patches.
3. **Cell sizes span 100x** (about 1,000 to over 100,000 native px^2). Stock Cellpose expects about 30 px cells, so no
   single scale fits all of them.
4. **The metric and protocol are strict.** Every one of the 2,321 cells counts, on whole samples at full resolution,
   and both FP and FN enter the denominator.

## Comparing with other teams (for example "stock 0.58, fine-tuned 0.84")
These numbers are only comparable if all four of the following match:
- **Formula.** If theirs is F1 or precision, our stock already reads 0.26 F1 or 0.78 precision, and adit_v3 reads
  0.66 F1 or 0.77 precision.
- **Data.** Organ, stain and samples. Cell-wall or nuclear stains are far easier for stock Cellpose than callus PolyT.
- **Evaluation region.** Whole samples at native resolution, versus crops, windows or downsampled masks.
- **Held-out images.** Whether the fine-tuned score is on images (or other crops of the same images) seen in training.

The fair comparison is relative gain, or both teams' predictions scored with the same `evalkit`. Our stock → final is
0.150 → 0.487 (**x3.2**, 40% of the remaining error removed); theirs, as quoted (AP@50), is 0.58 → 0.84 (x1.45, 62%).
Stock Cellpose is the same model for both teams. It scores 0.58 on their task and 0.150 on ours, so their task is about
4x easier for Cellpose before any training.

Protocol sensitivity: the same adit_v3 predictions, always TP / (TP + FP + FN) at IoU 0.5 (`training_runs/scripts/protocol_check.py`):
| protocol | AP@0.5 |
|---|---|
| whole samples, native resolution, all cells (ours) | **0.487** |
| masks downsampled 3x | 0.484 |
| small cells (< 5,000 px^2) ignored | 0.526 |
| mean over 512 px tiles (3x) with >= 10 cells | 0.511 |
| easiest 25% of those tiles only | 0.727 |

## Training (adit_v3)
- **Loss:** the standard Cellpose loss.
  - Flow term: MSE between the predicted flows and 5x the true flows, halved.
  - Cell term: binary cross-entropy (with logits) between the predicted cell probability and the foreground mask.
  - We tested a boundary-weighted variant (extra weight where touching cells meet). It was worse (0.412-0.416 vs
    0.431 single pass) and was not used.
- **Optimizer:** AdamW, lr 1e-5, weight decay 0.1, batch 1, 512 px crops, fp32 weights with TF32 matmuls, seed 0.
- **Stage 1, synthetic only:** 1,200 synthetic pairs, 50 epochs x 200 images. Masks are virtual sections of 3D tissue
  meshes; images come from the calibrated procedural generator and are then made realistic by the pix2pix GAN refiner.
- **Stage 2, real only:** 139 crops of callus 9, 3, 4, 6, 10 at 3x, 100 epochs x 100 images.

## Inference ("factors" = downscale factors of the 12k x 12k image)
- **Scales:** the model runs at 3x, 6x, 4x and 2x.
- **Inputs:** each scale uses two inputs, the plain image and a CLAHE version, with test-time augmentation; the outputs
  are averaged.
- **Merge** (on the 2x grid):
  1. keep the 3x cells;
  2. 6x cells of >= 50,000 px^2 replace the 3x cells inside them;
  3. add 4x cells lying on free pixels;
  4. add 2x cells of >= 4,000 px^2 lying on free pixels.
- **Thresholds:** cellprob 0.0 and flow 0.4 (Cellpose defaults).

## Results ladder (validation AP@0.5)
| step | AP@0.5 |
|---|---|
| stock Cellpose-SAM (best single scale) | 0.150 |
| fine-tuned Cellpose-SAM on real (single pass, 3x) | 0.409 |
| Cellpose-DINO on real (single pass, 3x) | 0.431 |
| + 3-scale merge + test-time augmentation (adit_v1) | 0.464 |
| + 2x size rule + 4x pass + CLAHE average (adit_v2) | 0.481 |
| + synthetic pretraining (adit_v3) | **0.487** |

## What the synthetic data does (validation AP@0.5)
| experiment | AP@0.5 |
|---|---|
| stock Cellpose-SAM | 0.150 |
| synthetic only, naive renderer (outlines + noise) | 0.154 |
| synthetic only, our calibrated generator | 0.216 |
| synthetic only, generator + GAN refiner | **0.235** (+57% over stock, no real labels) |

Training order (Cellpose-DINO; single pass at 3x / full adit_v2 pipeline):

| order | single pass 3x | full pipeline |
|---|---|---|
| **synthetic → real (adit_v3)** | 0.441 | **0.487** |
| real only | 0.431 | 0.481 |
| real → synthetic → real | 0.443 | 0.479 |
| real → synthetic | 0.375 | 0.414 |

Takeaways:
- Realism matters, and the GAN refiner helps.
- Synthetic data works as a warm-up before real data; training on it last costs about 0.07.
- The pretraining gain is small (+0.006 in the full pipeline, +0.010 single pass), about the size of seed-to-seed noise
  (real-only seeds score 0.424-0.431 single pass).

## Is it overfitting?
- **The model is not memorising.** Single pass at 3x, it scores 0.486 on its own training samples and 0.441 on
  validation (real-only model: 0.477 vs 0.431). Training samples alone range 0.435-0.521.
- **The real risk is choosing on validation.** Inference rules and the v2/v3 choice were picked on validation 1 + 2, so
  0.487 is somewhat optimistic. Each rule improved both validation samples, but v3 vs v2 is within noise. Expect the test
  score a little lower.

## Where the remaining errors are (adit_v1 error analysis, validation)
| error | cells | AP@0.5 if fixed |
|---|---|---|
| missed: no prediction at all | 492 | 0.644 |
| merged with a neighbour | 338 | 0.602 |
| fragment false positives | 245 | 0.510 |

Missed cells get high cell probability, but the network's flows there are incoherent.

Tried and rejected:
| idea | AP@0.5 |
|---|---|
| splitting non-convex cells | 0.453 |
| growing cells | <= 0.465 |
| looser flow check | <= 0.389 |
| Gaussian denoising | 0.444 |
| DAPI nuclei as seeds | not usable: 94% of cells show no nucleus |
| PolyT + DAPI or + transcripts as input | no gain |

Logs: `training_runs/final/v2_analysis/`.
