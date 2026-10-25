# New inference techniques on our cpsam checkpoints (no retraining)

Strict team evalkit only (native resolution, whole samples, counts pooled over samples). One run per checkpoint: differences of ~0.005 are within run-to-run noise. Settings fixed before the run (infer_new.py).

## fr_real_e100_s2 (VAL samples scored: [1, 2, 6, 10])

### VAL 1 + 2

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall S / M / L | FP | s / sample | Δ vs our model | Δ vs our + Adit |
|---|---|---|---|---|---|---|---|---|---|
| baseline: stock cpsam_v2 (team two-pass) | **0.186** | 0.097 | 0.54 | 0.22 | 0.04 / 0.22 / 0.49 | 436 | 0 |  |  |
| our model (team two-pass) | **0.442** | 0.222 | 0.79 | 0.50 | 0.15 / 0.51 / 0.92 | 311 | 15 | +0.000 |  |
| our model + Adit's inference (ms + TTA) | **0.464** | 0.232 | 0.76 | 0.54 | 0.17 / 0.55 / 0.94 | 391 | 104 | +0.022 | +0.000 |
| N1 shifted-grid flows | **0.466** | 0.233 | 0.77 | 0.54 | 0.16 / 0.55 / 0.95 | 376 | 211 | +0.025 | +0.003 |
| N2a confidence fusion, all scales | **0.454** | 0.230 | 0.73 | 0.54 | 0.18 / 0.55 / 0.93 | 455 | 108 | +0.012 | -0.010 |
| N2b + confident small 2x cells | **0.456** | 0.228 | 0.74 | 0.54 | 0.18 / 0.55 / 0.94 | 444 | 104 | +0.015 | -0.007 |
| N2c + all small 2x cells (probe) | **0.456** | 0.228 | 0.74 | 0.54 | 0.18 / 0.55 / 0.94 | 445 | 104 | +0.014 | -0.008 |
| N3 cross-scale split of merged cells | **0.466** | 0.232 | 0.76 | 0.55 | 0.17 / 0.56 / 0.94 | 396 | 104 | +0.025 | +0.003 |
| N4a flow fusion (equal) | **0.400** | 0.213 | 0.80 | 0.45 | 0.11 / 0.47 / 0.63 | 260 | 110 | -0.041 | -0.063 |
| N4b flow fusion (cellprob-weighted) | **0.401** | 0.213 | 0.80 | 0.45 | 0.11 / 0.47 / 0.64 | 260 | 110 | -0.040 | -0.062 |
| N4c Adit + fused-flow cells | **0.462** | 0.231 | 0.76 | 0.54 | 0.17 / 0.55 / 0.94 | 400 | 112 | +0.021 | -0.001 |
| N5 Adit + PolyT-model cells | **0.459** | 0.228 | 0.73 | 0.55 | 0.18 / 0.57 / 0.95 | 485 | 124 | +0.018 | -0.005 |
| C1 shifted-grid + confident small | **0.460** | 0.229 | 0.75 | 0.54 | 0.18 / 0.55 / 0.95 | 427 | 212 | +0.018 | -0.004 |
| N6 Adit + 1x small cells | **0.448** | 0.224 | 0.72 | 0.54 | 0.18 / 0.55 / 0.94 | 494 | 434 | +0.007 | -0.015 |
| N6 shifted-grid + 1x small cells | **0.452** | 0.225 | 0.73 | 0.54 | 0.18 / 0.55 / 0.95 | 476 | 542 | +0.010 | -0.012 |
| N6 C1 + 1x small cells | **0.451** | 0.224 | 0.72 | 0.55 | 0.19 / 0.55 / 0.95 | 486 | 543 | +0.010 | -0.013 |
| N6p Adit + all 1x small cells (probe) | **0.446** | 0.224 | 0.71 | 0.54 | 0.18 / 0.55 / 0.94 | 507 | 434 | +0.005 | -0.017 |

Per sample AP@0.5:

| Inference | callus 1 | callus 2 |
|---|---|---|
| our model (team two-pass) | 0.458 | 0.424 |
| our model + Adit's inference (ms + TTA) | 0.486 | 0.440 |
| N1 shifted-grid flows | 0.493 | 0.439 |
| N2a confidence fusion, all scales | 0.487 | 0.420 |
| N2b + confident small 2x cells | 0.488 | 0.424 |
| N2c + all small 2x cells (probe) | 0.488 | 0.424 |
| N3 cross-scale split of merged cells | 0.490 | 0.442 |
| N4a flow fusion (equal) | 0.414 | 0.385 |
| N4b flow fusion (cellprob-weighted) | 0.414 | 0.387 |
| N4c Adit + fused-flow cells | 0.484 | 0.439 |
| N5 Adit + PolyT-model cells | 0.490 | 0.427 |
| C1 shifted-grid + confident small | 0.492 | 0.426 |
| N6 Adit + 1x small cells | 0.487 | 0.410 |
| N6 shifted-grid + 1x small cells | 0.492 | 0.413 |
| N6 C1 + 1x small cells | 0.492 | 0.411 |
| N6p Adit + all 1x small cells (probe) | 0.484 | 0.409 |

### VAL 1, 2, 6, 10

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall S / M / L | FP | s / sample | Δ vs our model | Δ vs our + Adit |
|---|---|---|---|---|---|---|---|---|---|
| baseline: stock cpsam_v2 (team two-pass) | **0.224** | 0.094 | 0.54 | 0.28 | 0.15 / 0.29 / 0.38 | 1261 | 0 |  |  |
| our model (team two-pass) | **0.478** | 0.230 | 0.76 | 0.56 | 0.29 / 0.59 / 0.84 | 950 | 16 | +0.000 |  |
| our model + Adit's inference (ms + TTA) | **0.490** | 0.230 | 0.74 | 0.59 | 0.30 / 0.62 / 0.86 | 1098 | 137 | +0.012 | +0.000 |
| N1 shifted-grid flows | **0.492** | 0.232 | 0.75 | 0.59 | 0.30 / 0.62 / 0.86 | 1074 | 282 | +0.014 | +0.002 |
| N2a confidence fusion, all scales | **0.482** | 0.228 | 0.72 | 0.59 | 0.33 / 0.62 / 0.84 | 1239 | 142 | +0.004 | -0.008 |
| N2b + confident small 2x cells | **0.486** | 0.227 | 0.73 | 0.59 | 0.33 / 0.62 / 0.86 | 1207 | 137 | +0.007 | -0.005 |
| N2c + all small 2x cells (probe) | **0.485** | 0.227 | 0.73 | 0.59 | 0.33 / 0.62 / 0.86 | 1208 | 137 | +0.007 | -0.005 |
| N3 cross-scale split of merged cells | **0.490** | 0.230 | 0.74 | 0.60 | 0.31 / 0.62 / 0.86 | 1154 | 137 | +0.012 | +0.000 |
| N4a flow fusion (equal) | **0.442** | 0.224 | 0.79 | 0.50 | 0.22 / 0.55 / 0.58 | 725 | 148 | -0.036 | -0.048 |
| N4b flow fusion (cellprob-weighted) | **0.443** | 0.224 | 0.79 | 0.50 | 0.22 / 0.55 / 0.59 | 724 | 146 | -0.035 | -0.047 |
| N4c Adit + fused-flow cells | **0.489** | 0.229 | 0.74 | 0.59 | 0.30 / 0.62 / 0.86 | 1114 | 147 | +0.011 | -0.001 |
| N5 Adit + PolyT-model cells | **0.486** | 0.226 | 0.72 | 0.60 | 0.32 / 0.63 / 0.86 | 1270 | 157 | +0.008 | -0.004 |
| C1 shifted-grid + confident small | **0.489** | 0.229 | 0.73 | 0.60 | 0.33 / 0.62 / 0.86 | 1179 | 282 | +0.010 | -0.002 |

Per sample AP@0.5:

| Inference | callus 1 | callus 2 | callus 6 | callus 10 |
|---|---|---|---|---|
| our model (team two-pass) | 0.458 | 0.424 | 0.456 | 0.519 |
| our model + Adit's inference (ms + TTA) | 0.486 | 0.440 | 0.481 | 0.518 |
| N1 shifted-grid flows | 0.493 | 0.439 | 0.479 | 0.520 |
| N2a confidence fusion, all scales | 0.487 | 0.420 | 0.476 | 0.511 |
| N2b + confident small 2x cells | 0.488 | 0.424 | 0.480 | 0.515 |
| N2c + all small 2x cells (probe) | 0.488 | 0.424 | 0.480 | 0.515 |
| N3 cross-scale split of merged cells | 0.490 | 0.442 | 0.482 | 0.515 |
| N4a flow fusion (equal) | 0.414 | 0.385 | 0.406 | 0.495 |
| N4b flow fusion (cellprob-weighted) | 0.414 | 0.387 | 0.408 | 0.496 |
| N4c Adit + fused-flow cells | 0.484 | 0.439 | 0.480 | 0.517 |
| N5 Adit + PolyT-model cells | 0.490 | 0.427 | 0.484 | 0.513 |
| C1 shifted-grid + confident small | 0.492 | 0.426 | 0.479 | 0.519 |

## fr_real_e200_s1 (VAL samples scored: [1, 2, 6, 10])

### VAL 1 + 2

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall S / M / L | FP | s / sample | Δ vs our model | Δ vs our + Adit |
|---|---|---|---|---|---|---|---|---|---|
| baseline: stock cpsam_v2 (team two-pass) | **0.186** | 0.097 | 0.54 | 0.22 | 0.04 / 0.22 / 0.49 | 436 | 0 |  |  |
| our model (team two-pass) | **0.458** | 0.218 | 0.77 | 0.53 | 0.20 / 0.54 / 0.94 | 376 | 24 | +0.000 |  |
| our model + Adit's inference (ms + TTA) | **0.483** | 0.228 | 0.74 | 0.58 | 0.19 / 0.59 / 0.95 | 460 | 164 | +0.024 | +0.000 |
| N1 shifted-grid flows | **0.479** | 0.229 | 0.74 | 0.57 | 0.19 / 0.58 / 0.96 | 456 | 334 | +0.021 | -0.004 |
| N2a confidence fusion, all scales | **0.479** | 0.222 | 0.73 | 0.58 | 0.21 / 0.60 / 0.95 | 505 | 171 | +0.021 | -0.004 |
| N2b + confident small 2x cells | **0.481** | 0.226 | 0.74 | 0.58 | 0.21 / 0.59 / 0.95 | 482 | 164 | +0.022 | -0.002 |
| N2c + all small 2x cells (probe) | **0.480** | 0.226 | 0.73 | 0.58 | 0.21 / 0.59 / 0.95 | 486 | 164 | +0.022 | -0.003 |
| N3 cross-scale split of merged cells | **0.485** | 0.227 | 0.74 | 0.58 | 0.19 / 0.60 / 0.97 | 472 | 165 | +0.027 | +0.003 |
| N4a flow fusion (equal) | **0.421** | 0.216 | 0.79 | 0.48 | 0.12 / 0.50 / 0.64 | 298 | 175 | -0.037 | -0.061 |
| N4b flow fusion (cellprob-weighted) | **0.423** | 0.217 | 0.79 | 0.48 | 0.12 / 0.50 / 0.65 | 292 | 175 | -0.035 | -0.060 |
| N4c Adit + fused-flow cells | **0.482** | 0.227 | 0.74 | 0.58 | 0.19 / 0.59 / 0.96 | 467 | 178 | +0.024 | -0.000 |
| N5 Adit + PolyT-model cells | **0.484** | 0.226 | 0.73 | 0.59 | 0.21 / 0.60 / 0.95 | 493 | 184 | +0.026 | +0.001 |
| C1 shifted-grid + confident small | **0.476** | 0.227 | 0.73 | 0.58 | 0.21 / 0.59 / 0.96 | 484 | 335 | +0.018 | -0.007 |
| N6 Adit + 1x small cells | **0.473** | 0.222 | 0.72 | 0.58 | 0.22 / 0.59 / 0.95 | 535 | 645 | +0.015 | -0.009 |
| N6 shifted-grid + 1x small cells | **0.468** | 0.224 | 0.71 | 0.58 | 0.22 / 0.59 / 0.96 | 537 | 815 | +0.010 | -0.015 |
| N6 C1 + 1x small cells | **0.466** | 0.223 | 0.71 | 0.58 | 0.22 / 0.59 / 0.96 | 552 | 816 | +0.007 | -0.017 |
| N6p Adit + all 1x small cells (probe) | **0.472** | 0.222 | 0.71 | 0.58 | 0.22 / 0.59 / 0.95 | 543 | 645 | +0.014 | -0.010 |

Per sample AP@0.5:

| Inference | callus 1 | callus 2 |
|---|---|---|
| our model (team two-pass) | 0.476 | 0.439 |
| our model + Adit's inference (ms + TTA) | 0.519 | 0.445 |
| N1 shifted-grid flows | 0.512 | 0.444 |
| N2a confidence fusion, all scales | 0.515 | 0.441 |
| N2b + confident small 2x cells | 0.516 | 0.444 |
| N2c + all small 2x cells (probe) | 0.516 | 0.443 |
| N3 cross-scale split of merged cells | 0.526 | 0.444 |
| N4a flow fusion (equal) | 0.435 | 0.407 |
| N4b flow fusion (cellprob-weighted) | 0.435 | 0.409 |
| N4c Adit + fused-flow cells | 0.518 | 0.446 |
| N5 Adit + PolyT-model cells | 0.522 | 0.445 |
| C1 shifted-grid + confident small | 0.511 | 0.441 |
| N6 Adit + 1x small cells | 0.513 | 0.433 |
| N6 shifted-grid + 1x small cells | 0.505 | 0.430 |
| N6 C1 + 1x small cells | 0.504 | 0.427 |
| N6p Adit + all 1x small cells (probe) | 0.512 | 0.431 |

### VAL 1, 2, 6, 10

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall S / M / L | FP | s / sample | Δ vs our model | Δ vs our + Adit |
|---|---|---|---|---|---|---|---|---|---|
| baseline: stock cpsam_v2 (team two-pass) | **0.224** | 0.094 | 0.54 | 0.28 | 0.15 / 0.29 / 0.38 | 1261 | 0 |  |  |
| our model (team two-pass) | **0.476** | 0.222 | 0.73 | 0.58 | 0.32 / 0.60 / 0.86 | 1145 | 15 | +0.000 |  |
| our model + Adit's inference (ms + TTA) | **0.491** | 0.222 | 0.71 | 0.61 | 0.33 / 0.64 / 0.87 | 1324 | 105 | +0.015 | +0.000 |
| N1 shifted-grid flows | **0.489** | 0.224 | 0.71 | 0.61 | 0.33 / 0.64 / 0.87 | 1319 | 214 | +0.013 | -0.002 |
| N2a confidence fusion, all scales | **0.489** | 0.219 | 0.70 | 0.62 | 0.36 / 0.65 / 0.86 | 1452 | 110 | +0.013 | -0.002 |
| N2b + confident small 2x cells | **0.488** | 0.220 | 0.70 | 0.62 | 0.35 / 0.64 / 0.87 | 1400 | 105 | +0.012 | -0.003 |
| N2c + all small 2x cells (probe) | **0.488** | 0.220 | 0.70 | 0.62 | 0.35 / 0.64 / 0.87 | 1405 | 105 | +0.012 | -0.003 |
| N3 cross-scale split of merged cells | **0.490** | 0.221 | 0.70 | 0.62 | 0.34 / 0.65 / 0.87 | 1408 | 106 | +0.014 | -0.001 |
| N4a flow fusion (equal) | **0.452** | 0.221 | 0.76 | 0.53 | 0.25 / 0.57 / 0.60 | 886 | 112 | -0.024 | -0.039 |
| N4b flow fusion (cellprob-weighted) | **0.453** | 0.222 | 0.76 | 0.53 | 0.25 / 0.57 / 0.61 | 882 | 112 | -0.023 | -0.038 |
| N4c Adit + fused-flow cells | **0.491** | 0.222 | 0.71 | 0.61 | 0.33 / 0.64 / 0.87 | 1334 | 114 | +0.015 | -0.000 |
| N5 Adit + PolyT-model cells | **0.490** | 0.220 | 0.70 | 0.62 | 0.35 / 0.65 / 0.87 | 1415 | 125 | +0.014 | -0.001 |
| C1 shifted-grid + confident small | **0.486** | 0.222 | 0.70 | 0.61 | 0.35 / 0.64 / 0.87 | 1403 | 214 | +0.010 | -0.005 |

Per sample AP@0.5:

| Inference | callus 1 | callus 2 | callus 6 | callus 10 |
|---|---|---|---|---|
| our model (team two-pass) | 0.476 | 0.439 | 0.463 | 0.497 |
| our model + Adit's inference (ms + TTA) | 0.519 | 0.445 | 0.475 | 0.504 |
| N1 shifted-grid flows | 0.512 | 0.444 | 0.479 | 0.501 |
| N2a confidence fusion, all scales | 0.515 | 0.441 | 0.477 | 0.502 |
| N2b + confident small 2x cells | 0.516 | 0.444 | 0.473 | 0.500 |
| N2c + all small 2x cells (probe) | 0.516 | 0.443 | 0.473 | 0.500 |
| N3 cross-scale split of merged cells | 0.526 | 0.444 | 0.473 | 0.500 |
| N4a flow fusion (equal) | 0.435 | 0.407 | 0.403 | 0.497 |
| N4b flow fusion (cellprob-weighted) | 0.435 | 0.409 | 0.406 | 0.497 |
| N4c Adit + fused-flow cells | 0.518 | 0.446 | 0.474 | 0.504 |
| N5 Adit + PolyT-model cells | 0.522 | 0.445 | 0.477 | 0.501 |
| C1 shifted-grid + confident small | 0.511 | 0.441 | 0.477 | 0.497 |

## Ranking: Δ AP@0.5 vs our model + Adit's inference (R1)

| Method | e100_s2 VAL 1 + 2 | e100_s2 VAL 1, 2, 6, 10 | e200_s1 VAL 1 + 2 | e200_s1 VAL 1, 2, 6, 10 | mean | up |
|---|---|---|---|---|---|---|
| N3 cross-scale split of merged cells | +0.003 | +0.000 | +0.003 | -0.001 | +0.001 | 3/4 |
| our model + Adit's inference (ms + TTA) | +0.000 | +0.000 | +0.000 | +0.000 | +0.000 | 0/4 |
| N1 shifted-grid flows | +0.003 | +0.002 | -0.004 | -0.002 | -0.000 | 2/4 |
| N4c Adit + fused-flow cells | -0.001 | -0.001 | -0.000 | -0.000 | -0.001 | 0/4 |
| N5 Adit + PolyT-model cells | -0.005 | -0.004 | +0.001 | -0.001 | -0.002 | 1/4 |
| N2b + confident small 2x cells | -0.007 | -0.005 | -0.002 | -0.003 | -0.004 | 0/4 |
| C1 shifted-grid + confident small | -0.004 | -0.002 | -0.007 | -0.005 | -0.004 | 0/4 |
| N2c + all small 2x cells (probe) | -0.008 | -0.005 | -0.003 | -0.003 | -0.005 | 0/4 |
| N2a confidence fusion, all scales | -0.010 | -0.008 | -0.004 | -0.002 | -0.006 | 0/4 |
| N6 Adit + 1x small cells | -0.015 |  | -0.009 |  | -0.012 | 0/2 |
| N6 shifted-grid + 1x small cells | -0.012 |  | -0.015 |  | -0.013 | 0/2 |
| N6p Adit + all 1x small cells (probe) | -0.017 |  | -0.010 |  | -0.014 | 0/2 |
| N6 C1 + 1x small cells | -0.013 |  | -0.017 |  | -0.015 | 0/2 |
| N4b flow fusion (cellprob-weighted) | -0.062 | -0.047 | -0.060 | -0.038 | -0.052 | 0/4 |
| N4a flow fusion (equal) | -0.063 | -0.048 | -0.061 | -0.039 | -0.053 | 0/4 |

