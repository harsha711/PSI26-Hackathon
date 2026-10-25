# Mask coverage and "same model on real vs synthetic" (Team 4, Sat Oct 24, ~3 pm)

Prompted by the organizers' representative: check that the masks cover the tissue, and run the same Cellpose model on
real and on synthetic images. Development samples 9, 3, 4 and spares 6, 10 only; no validation or test images were used
here. All images at 3x downsampling.

## A. Do the hand-drawn callus masks cover the tissue?
| Sample | Cells | PolyT signal near the tissue that lies inside masks | DAPI signal inside masks | Decoded transcripts inside masks | Unlabelled gaps inside the tissue |
|---|---|---|---|---|---|
| 9 | 1,885 | 97.1% | 97.4% | 99.8% | 0.1% of tissue area |
| 3 | 707 | 93.8% | 88.2% | 97.0% | 0.0% |
| 4 | 2,600 | 96.9% | 96.0% | 98.8% | 0.0% |
| 6 | 774 | 97.3% | 92.6% | – | 0.0% |
| 10 | 2,290 | 96.1% | 97.3% | – | 0.3% |

- **Signal** = image (Gaussian σ 2) brighter than halfway from the background level to the brighter cytoplasm inside masks
  (75th percentile). PolyT is counted within 30 px of the tissue, because some samples have a smooth PolyT background glow
  beside the tissue.
  - Whole-image PolyT shares are 68–95%. A visual check of the lowest two (samples 4 and 10) shows that glow, not
    unannotated cells; almost no transcripts fall there (98.8% of sample 4's are inside masks).
  - A 30% threshold gives similar shares.
- Transcripts: raw MERSCOPE spots, x = column, y = row (verified alignment); development samples only.
- **Mask boundaries sit about 3 px (at 3x) inside the visible tissue edge.** Image signal stays at the cell's interior
  level for ~3 px outside the annotation, then fades over 5–10 px (491 cells at the tissue surface). Our renderer v3
  stepped down exactly at the mask line; `halo_post.py` now copies the real relation into the synthetic images.
- About half of the mask pixels are PolyT-dark (vacuoles), as expected for plant cells. Masks follow the cell outline,
  not only the bright cytoplasm.
- **Reading:** the masks cover the tissue's cells; signal outside them is mostly background glow, specks and a thin
  ~3 px rim at the tissue surface. This fits callus masks hand-drawn with Cellpose support. Our Friday check found all 11
  masks complete, and none looked like raw Cellpose output.

## B. The same Cellpose model on real and synthetic images
**B1. Stock Cellpose-SAM (no fine-tuning) on 40 random 512² crops per set; pooled AP@0.5 against each crop's own masks.**
Higher than on real crops means the synthetic set is easier than real data.

| Image set | Two channels (PolyT + DAPI): tissue / sections | PolyT only: tissue / sections |
|---|---|---|
| **Real development crops** | **0.164** | **0.155** |
| Naive (flat-shaded cells) | – | 0.710 / 0.533 |
| v1 renderer | – | 0.337 / 0.349 |
| v2b renderer | 0.410 / 0.242 | 0.321 / 0.317 |
| pix2pix generator (on v3 masks) | 0.363 / 0.225 | 0.403 / 0.280 |
| v3 renderer | 0.187 / 0.119 | 0.217 / 0.200 |
| Calibrated (v2c + real-statistic ranges) | 0.148 / 0.105 | 0.178 / 0.169 |

- Naive, v1, v2b and pix2pix images are 1.5–4× easier for Cellpose than real ones. v3 and the calibrated sets are about as
  hard as real crops.

**B2. A Cellpose model fine-tuned on real crops (real_only_both, seed 0), on 94 held-out tiles of samples 6 and 10.** Each
tile is scored as the real image and as generated images drawn from the same masks; pooled AP@0.5 against those masks.
Lower than on real images means borders the real-trained model does not recognise.

| Image from the same masks | AP@0.5 |
|---|---|
| **Real image** | **0.455** |
| Diffusion generator, stochastic sampler (η = 1) | 0.374 |
| Diffusion, no statistics input | 0.356 |
| pix2pix generator | 0.350 |
| Diffusion, conditioned on real image statistics (production setting) | 0.309 |
| v3 renderer | 0.188 |
| v3 refined by diffusion (SDEdit, 3 strengths) | 0.178–0.217 |

- v3's borders differ most from real borders, consistent with the boundary step in section A. The learned generators
  come closer but fail other realism checks (noise 3–5× real; KS distances above v3's).

**B3. The reverse direction: train on synthetic, test on real (validation callus 1 + 2, two-pass AP@0.5).**
Stock 0.179 · synthetic only 0.25–0.29 two-pass (0.23–0.28 at 3x, six runs) · real only 0.407 ± 0.011 (3 seeds) · synthetic pretraining → real fine-tuning
0.431 ± 0.016 (3 seeds; paired gain +0.024, positive on all 3 seeds). Full table: `results_val_summary.md`.

Sources: `mask_coverage.py` (laptop caches), VM `runs/difficulty_probe*.json`, `runs/tx_check.json`, Brev
`gen_runs/ddpm_a100/check_{final,eta1,hybrid}.json`, `localwork/assoc_local/`.
