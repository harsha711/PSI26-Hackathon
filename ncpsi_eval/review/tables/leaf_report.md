# Leaf experiment: can callus + leaf, or everything in one, solve leaf?

User-approved use of the leaf test organ (2026-10-25 03:30). Leaf scores: strict team-evalkit scoring on 12 fixed 6,000 x 6,000 native blocks per leaf (>= 20% labelled, seed 2026), counts pooled over blocks. Arms with leaf in training are scored only on the OTHER leaf (2-fold). Mean ± sd over 3 seeds unless noted.

Callus TRAIN median cell diameter 118 native px (39 px at 3x). leaf_1: 7,587 cells, median diameter 188 px (factor 4.8), labelled 14%. leaf_2: 8,473 cells, median diameter 180 px (factor 4.6), labelled 13%.

Mask provenance (raster_order ~1.0 = numbered like raw Cellpose output; ~0.5 = drawing order): leaf_1: dtype uint32, n_cells 7587, max_id 66495, id_gaps 0.886, raster_order 0.545; leaf_2: dtype uint32, n_cells 8485, max_id 99999, id_gaps 0.915, raster_order 0.559

## Held-out leaf, headline: two-pass at the leaf-matched factor (5x + 10x)

| Arm | leaf_1 AP@0.5 | leaf_2 AP@0.5 | both leaves AP@0.5 | both AP@0.75 | precision | recall | recall S / M / L |
|---|---|---|---|---|---|---|---|
| baseline: stock cpsam_v2 | 0.058 | 0.068 | **0.063** | 0.038 | 0.20 | 0.08 | 0.05 / 0.07 / 0.17 |
| callus only (our model, 100 ep) | 0.206 ± 0.008 | 0.214 ± 0.003 | **0.210 ± 0.004** | 0.103 ± 0.003 | 0.75 ± 0.03 | 0.23 ± 0.00 | 0.07 / 0.14 / 0.66 |
| callus + IM + SAM (75/12.5/12.5, no leaf) | 0.206 ± 0.003 | 0.223 ± 0.003 | **0.215 ± 0.002** | 0.096 ± 0.004 | 0.77 ± 0.01 | 0.23 ± 0.00 | 0.06 / 0.14 / 0.70 |
| L3 callus + IM + SAM (33% each, no leaf) | 0.209 ± 0.002 (n 2) | 0.210 ± 0.005 (n 2) | **0.209 ± 0.003 (n 2)** | 0.105 ± 0.003 (n 2) | 0.80 ± 0.02 (n 2) | 0.22 ± 0.00 (n 2) | 0.03 / 0.14 / 0.69 |
| L1 callus + other leaf (50/50) | 0.452 ± 0.003 | 0.435 ± 0.005 | **0.444 ± 0.003** | 0.256 ± 0.002 | 0.86 ± 0.01 | 0.48 ± 0.00 | 0.06 / 0.45 / 0.93 |
| L2 callus + IM + SAM + other leaf (25% each) | 0.440 ± 0.003 | 0.425 ± 0.007 | **0.432 ± 0.005** | 0.244 ± 0.004 | 0.85 ± 0.00 | 0.47 ± 0.01 | 0.06 / 0.44 / 0.91 |

## Held-out leaf, callus protocol: two-pass 3x + 6x

| Arm | leaf_1 AP@0.5 | leaf_2 AP@0.5 | both leaves AP@0.5 | both AP@0.75 | precision | recall | recall S / M / L |
|---|---|---|---|---|---|---|---|
| baseline: stock cpsam_v2 | 0.054 | 0.064 | **0.059** | 0.030 | 0.15 | 0.09 | 0.09 / 0.08 / 0.12 |
| callus only (our model, 100 ep) | 0.218 ± 0.002 | 0.228 ± 0.002 | **0.223 ± 0.002** | 0.102 ± 0.004 | 0.76 ± 0.03 | 0.24 ± 0.00 | 0.08 / 0.16 / 0.69 |
| callus + IM + SAM (75/12.5/12.5, no leaf) | 0.218 ± 0.005 | 0.246 ± 0.006 | **0.232 ± 0.005** | 0.096 ± 0.002 | 0.77 ± 0.01 | 0.25 ± 0.01 | 0.10 / 0.16 / 0.71 |
| L3 callus + IM + SAM (33% each, no leaf) | 0.224 ± 0.008 (n 2) | 0.241 ± 0.015 (n 2) | **0.232 ± 0.012 (n 2)** | 0.106 ± 0.000 (n 2) | 0.79 ± 0.02 (n 2) | 0.25 ± 0.01 (n 2) | 0.06 / 0.17 / 0.71 |
| L1 callus + other leaf (50/50) | 0.433 ± 0.003 | 0.425 ± 0.004 | **0.429 ± 0.002** | 0.250 ± 0.003 | 0.84 ± 0.01 | 0.47 ± 0.00 | 0.08 / 0.43 / 0.92 |
| L2 callus + IM + SAM + other leaf (25% each) | 0.409 ± 0.008 | 0.407 ± 0.008 | **0.408 ± 0.001** | 0.238 ± 0.006 | 0.85 ± 0.01 | 0.44 ± 0.00 | 0.08 / 0.40 / 0.91 |

## Factor sweep on leaf (no-training checkpoints; single pass, both leaves pooled)

| Checkpoint | f2 | f3 | f4 | f6 | two-pass 3+6 | two-pass 5+10 |
|---|---|---|---|---|---|---|
| stock_cpsam_v2 | 0.034 | 0.037 | 0.037 | 0.062 | 0.059 | 0.063 |
| fr_real_e100_s0 | 0.176 | 0.201 | 0.203 | 0.199 | 0.222 | 0.213 |
| fr_real_e100_s1 | 0.193 | 0.210 | 0.204 | 0.199 | 0.225 | 0.206 |
| fr_real_e100_s2 | 0.174 | 0.197 | 0.200 | 0.197 | 0.221 | 0.211 |
| tx_imsam25_s0 | 0.188 | 0.207 | 0.207 | 0.206 | 0.233 | 0.215 |
| lf_imsam_eq_s0 | 0.177 | 0.200 | 0.200 | 0.200 | 0.224 | 0.207 |

## Cost on callus: same arms on callus VAL (strict team evalkit, team two-pass)

| Arm | VAL 1 + 2 AP@0.5 | VAL 1, 2, 6, 10 AP@0.5 |
|---|---|---|
| baseline: stock cpsam_v2 | 0.186 | 0.224 |
| callus only (our model, 100 ep) | 0.440 ± 0.001 | 0.475 ± 0.003 |
| callus + IM + SAM (75/12.5/12.5, no leaf) | 0.442 ± 0.010 | 0.472 ± 0.008 |
| L3 callus + IM + SAM (33% each, no leaf) | 0.438 ± 0.003 | 0.463 ± 0.004 |
| L1 callus + other leaf (50/50) | 0.434 ± 0.005 (n 6) | 0.468 ± 0.004 (n 6) |
| L2 callus + IM + SAM + other leaf (25% each) | 0.433 ± 0.011 (n 6) | 0.460 ± 0.004 (n 6) |

L1 / L2 callus rows pool both folds (6 models: 2 folds x 3 seeds).
