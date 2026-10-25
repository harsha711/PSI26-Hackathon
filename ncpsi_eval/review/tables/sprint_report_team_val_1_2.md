# Sprint results: does synthetic data add value on real VAL tissue?

Official = strict team evalkit (`team_eval.py`), TEAM PROTOCOL: VAL callus 1 + 2 only unless marked; diagnostic = lenient `evaluate.py` (18 VAL crops at 3x, predictions outside the annotation ignored). Seed mean ± sd. Every arm: init cpsam, DAPI + PolyT, 100 epochs x 100 patches = 10,000 optimizer steps; synthetic patches replace real ones. TEST untouched.

## Phase 3: low-dose synthetic on all 3 labelled specimens

| Arm | seeds | **AP@0.5 two-pass** (official) | AP@0.75 two-pass | AP@0.5 3x | AP@0.5 VAL 1+2 | Recall S / M / L | lenient AP@0.5 | lenient AP@0.75 | lenient recall S / M / L | paired Δ vs A | synthetic share planned → realised | steps |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A  100% real (control) | 3 | **0.440 ± 0.001** | 0.226 ± 0.003 | 0.431 ± 0.002 | 0.440 ± 0.001 | 0.15 / 0.51 / 0.92 | 0.470 ± 0.007 | 0.219 ± 0.003 | 0.29 / 0.61 / 0.79 | - | 0% → 0.0 ± 0.0% | 10000 |
| B  90% real + 10% calibrated v5 | 3 | **0.443 ± 0.013** | 0.228 ± 0.003 | 0.436 ± 0.012 | 0.443 ± 0.013 | 0.15 / 0.51 / 0.93 | 0.476 ± 0.005 | 0.222 ± 0.002 | 0.30 / 0.62 / 0.80 | +0.002 ± 0.014 (n 3, 1 up) | 10% → 10.0 ± 0.1% | 10000 |
| C  75% real + 25% calibrated v5 | 3 | **0.439 ± 0.006** | 0.224 ± 0.004 | 0.432 ± 0.004 | 0.439 ± 0.006 | 0.15 / 0.51 / 0.93 | 0.473 ± 0.005 | 0.219 ± 0.002 | 0.30 / 0.62 / 0.79 | -0.001 ± 0.005 (n 3, 2 up) | 25% → 24.7 ± 0.7% | 10000 |
| D  75% real + 25% old v4 (renderer ablation) | 1 | **0.437** | 0.217 | 0.434 | 0.437 | 0.17 / 0.51 / 0.92 | 0.471 | 0.220 | 0.30 / 0.62 / 0.80 | -0.002 (n 1, 0 up) | 25% → 23.9% | 10000 |
| H  75% real + 25% hard-case v5 | 1 | **0.422** | 0.218 | 0.414 | 0.422 | 0.16 / 0.49 / 0.91 | 0.475 | 0.218 | 0.32 / 0.62 / 0.77 | -0.017 (n 1, 0 up) | 25% → 23.9% | 10000 |
| T  75% real + 25% failure-targeted v5 (LOSO, train only) | 3 | **0.436 ± 0.009** | 0.223 ± 0.005 | 0.429 ± 0.009 | 0.436 ± 0.009 | 0.15 / 0.51 / 0.92 | 0.471 | 0.222 | 0.29 / 0.61 / 0.81 | -0.004 ± 0.010 (n 3, 1 up) | 25% → 25.1% | 10000 |

Renderer comparisons at the same 25% share, paired by seed (AP@0.5 two-pass): v5 calibrated minus old v4 -0.005 (n 1, 0 up); failure-targeted minus calibrated (identical masks) -0.003 ± 0.010 (n 3, 2 up); hard-case minus calibrated -0.010 (n 1, 0 up).

### Per seed: B  90% real + 10% calibrated v5 vs A real-only (official two-pass, TEAM PROTOCOL: VAL callus 1 + 2 only)

| Seed | Real-only AP@0.5 | + synthetic AP@0.5 | Difference | Real-only AP@0.75 | + synthetic AP@0.75 | Difference | Δ per VAL sample (1 / 2 / 6 / 10) |
|---|---|---|---|---|---|---|---|
| 0 | 0.440 | 0.458 | +0.018 | 0.228 | 0.231 | +0.003 | +0.032 / +0.003 / -0.002 / +0.006 |
| 1 | 0.440 | 0.438 | -0.002 | 0.227 | 0.227 | +0.001 | +0.004 / -0.007 / -0.006 / -0.010 |
| 2 | 0.442 | 0.433 | -0.009 | 0.223 | 0.225 | +0.002 | -0.005 / -0.013 / +0.008 / -0.016 |
| Mean | 0.440 ± 0.001 | 0.443 ± 0.013 | +0.002 ± 0.014 (1/3 up) | 0.226 ± 0.003 | 0.228 ± 0.003 | | |

### Per seed: C  75% real + 25% calibrated v5 vs A real-only (official two-pass, TEAM PROTOCOL: VAL callus 1 + 2 only)

| Seed | Real-only AP@0.5 | + synthetic AP@0.5 | Difference | Real-only AP@0.75 | + synthetic AP@0.75 | Difference | Δ per VAL sample (1 / 2 / 6 / 10) |
|---|---|---|---|---|---|---|---|
| 0 | 0.440 | 0.432 | -0.007 | 0.228 | 0.220 | -0.008 | -0.001 / -0.013 / -0.016 / +0.005 |
| 1 | 0.440 | 0.442 | +0.002 | 0.227 | 0.224 | -0.003 | +0.010 / -0.006 / -0.011 / -0.003 |
| 2 | 0.442 | 0.442 | +0.001 | 0.223 | 0.228 | +0.005 | -0.002 / +0.004 / +0.002 / -0.018 |
| Mean | 0.440 ± 0.001 | 0.439 ± 0.006 | -0.001 ± 0.005 (2/3 up) | 0.226 ± 0.003 | 0.224 ± 0.004 | | |

### Per seed: T  75% real + 25% failure-targeted v5 (LOSO, train only) vs A real-only (official two-pass, TEAM PROTOCOL: VAL callus 1 + 2 only)

| Seed | Real-only AP@0.5 | + synthetic AP@0.5 | Difference | Real-only AP@0.75 | + synthetic AP@0.75 | Difference | Δ per VAL sample (1 / 2 / 6 / 10) |
|---|---|---|---|---|---|---|---|
| 0 | 0.440 | 0.434 | -0.006 | 0.228 | 0.218 | -0.010 | pending |
| 1 | 0.440 | 0.446 | +0.006 | 0.227 | 0.226 | -0.001 | pending |
| 2 | 0.442 | 0.428 | -0.013 | 0.223 | 0.226 | +0.004 | -0.017 / -0.009 / -0.003 / -0.021 |
| Mean | 0.440 ± 0.001 | 0.436 ± 0.009 | -0.004 ± 0.010 (1/3 up) | 0.226 ± 0.003 | 0.223 ± 0.005 | | |

## Both kits side by side (official: TEAM PROTOCOL: VAL callus 1 + 2 only; lenient: 18 crops of all 4 VAL samples, diagnostic)

| Candidate | seeds | OFFICIAL team evalkit AP@0.5 (two-pass) | OFFICIAL AP@0.75 | OFFICIAL AP@0.5 (3x) | lenient evaluate.py AP@0.5 (3x crops) | lenient AP@0.75 | lenient seeds |
|---|---|---|---|---|---|---|---|
| real-only 100 ep (final model) | 3 | 0.440 ± 0.001 | 0.226 ± 0.003 | 0.431 ± 0.002 | 0.470 ± 0.007 | 0.219 ± 0.003 | 3 |
| two-stage mesh 100 -> real 100 | 3 | 0.441 ± 0.002 | 0.226 ± 0.002 | 0.435 ± 0.002 | 0.480 ± 0.005 | 0.223 ± 0.001 | 3 |
| real + old mesh 50%, 200 ep | 3 | 0.446 ± 0.001 | 0.226 ± 0.002 | 0.442 ± 0.001 | 0.475 ± 0.006 | 0.218 ± 0.001 | 3 |
| real-only 200 ep | 3 | 0.445 ± 0.013 | 0.216 ± 0.007 | 0.444 ± 0.009 | 0.464 ± 0.001 | 0.209 ± 0.004 | 3 |
| B  90% real + 10% calibrated v5 | 3 | 0.443 ± 0.013 | 0.228 ± 0.003 | 0.436 ± 0.012 | 0.476 ± 0.005 | 0.222 ± 0.002 | 3 |
| C  75% real + 25% calibrated v5 | 3 | 0.439 ± 0.006 | 0.224 ± 0.004 | 0.432 ± 0.004 | 0.473 ± 0.005 | 0.219 ± 0.002 | 3 |
| D  75% real + 25% old v4 (renderer ablation) | 1 | 0.437 | 0.217 | 0.434 | 0.471 | 0.220 | 1 |
| H  75% real + 25% hard-case v5 | 1 | 0.422 | 0.218 | 0.414 | 0.475 | 0.218 | 1 |
| T  75% real + 25% failure-targeted v5 (LOSO, train only) | 3 | 0.436 ± 0.009 | 0.223 ± 0.005 | 0.429 ± 0.009 | 0.471 | 0.222 | 1 |

## Phase 4: annotation efficiency (1, 2, 3 labelled real specimens, ± 25% synthetic calibrated on the SAME specimens)

| Labelled specimens | k | real-only AP@0.5 | real + synthetic AP@0.5 | paired Δ | real-only AP@0.75 | + synthetic AP@0.75 | real-only recall S / M / L | + synthetic recall S / M / L | real-only VAL 1+2 | + synthetic VAL 1+2 | lenient real-only | lenient + synthetic |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| callus 9 | 1 | 0.396 ± 0.015 (n 3) | 0.398 ± 0.004 (n 3) | +0.001 ± 0.016 (n 3, 1 up) | 0.181 ± 0.007 | 0.190 ± 0.001 | 0.17 / 0.49 / 0.91 | 0.15 / 0.51 / 0.91 | 0.396 ± 0.015 | 0.398 ± 0.004 | 0.463 ± 0.002 | 0.465 ± 0.004 |
| callus 3 | 1 | 0.419 ± 0.012 (n 3) | 0.419 ± 0.002 (n 3) | -0.000 ± 0.012 (n 3, 1 up) | 0.209 ± 0.006 | 0.211 ± 0.007 | 0.13 / 0.49 / 0.94 | 0.13 / 0.49 / 0.94 | 0.419 ± 0.012 | 0.419 ± 0.002 | 0.398 ± 0.003 | 0.426 ± 0.004 |
| callus 4 | 1 | 0.433 ± 0.008 (n 3) | 0.415 ± 0.015 (n 3) | -0.018 ± 0.007 (n 3, 0 up) | 0.204 ± 0.003 | 0.196 ± 0.007 | 0.19 / 0.54 / 0.95 | 0.18 / 0.54 / 0.96 | 0.433 ± 0.008 | 0.415 ± 0.015 | 0.464 ± 0.002 | 0.472 ± 0.003 |
| callus 9 + 3 | 2 | 0.433 ± 0.008 (n 3) | 0.430 ± 0.002 (n 3) | -0.003 ± 0.006 (n 3, 1 up) | 0.215 ± 0.004 | 0.213 ± 0.001 | 0.15 / 0.51 / 0.89 | 0.14 / 0.50 / 0.91 | 0.433 ± 0.008 | 0.430 ± 0.002 | 0.467 ± 0.003 | 0.480 ± 0.002 |
| callus 9 + 4 | 2 | 0.419 ± 0.006 (n 3) | 0.420 ± 0.018 (n 3) | +0.001 ± 0.017 (n 3, 1 up) | 0.204 ± 0.002 | 0.204 ± 0.005 | 0.17 / 0.52 / 0.93 | 0.16 / 0.52 / 0.94 | 0.419 ± 0.006 | 0.420 ± 0.018 | 0.475 ± 0.006 | 0.478 ± 0.000 |
| callus 3 + 4 | 2 | 0.452 ± 0.001 (n 3) | 0.447 ± 0.012 (n 3) | -0.006 ± 0.012 (n 3, 1 up) | 0.227 ± 0.005 | 0.227 ± 0.005 | 0.17 / 0.53 / 0.96 | 0.15 / 0.52 / 0.95 | 0.452 ± 0.001 | 0.447 ± 0.012 | 0.464 ± 0.002 | 0.476 ± 0.005 |
| callus 9 + 3 + 4 | 3 | 0.440 ± 0.001 (n 3) | 0.439 ± 0.006 (n 3) | -0.001 ± 0.005 (n 3, 2 up) | 0.226 ± 0.003 | 0.224 ± 0.004 | 0.15 / 0.51 / 0.92 | 0.15 / 0.51 / 0.93 | 0.440 ± 0.001 | 0.439 ± 0.006 | 0.470 ± 0.007 | 0.473 ± 0.005 |

Pooled over subsets of the same size (every subset x seed):

| k labelled specimens | real-only AP@0.5 | real + synthetic AP@0.5 | difference of means |
|---|---|---|---|
| 1 | 0.416 ± 0.019 (n 9) | 0.411 ± 0.013 (n 9) | -0.006 |
| 2 | 0.435 ± 0.015 (n 9) | 0.432 ± 0.016 (n 9) | -0.003 |
| 3 | 0.440 ± 0.001 (n 3) | 0.439 ± 0.006 (n 3) | -0.001 |

## Extra REAL tissue: callus + 25% other-tissue crops (real data, NOT synthetic; same 10,000 steps)

| Arm | seeds | AP@0.5 | AP@0.75 | small-cell recall | AP@0.5 VAL 1+2 | lenient AP@0.5 | paired Δ vs callus-only | Δ per VAL sample (1 / 2 / 6 / 10), seed mean |
|---|---|---|---|---|---|---|---|---|
| callus + IM | 1 | 0.440 | 0.221 | 0.17 | 0.440 | 0.473 | +0.000 (n 1, 0 up) | +0.012 / -0.012 / -0.005 / +0.004 |
| callus + SAM | 1 | 0.435 | 0.218 | 0.17 | 0.435 | 0.475 | -0.005 (n 1, 0 up) | +0.000 / -0.010 / -0.012 / +0.006 |
| callus only (control A) | 3 | 0.440 ± 0.001 | 0.226 ± 0.003 | 0.15 ± 0.01 | 0.440 ± 0.001 | 0.470 ± 0.007 | - | - |

## Per VAL sample (official two-pass AP@0.5, seed mean)

| Family | callus 1 | callus 2 | callus 6 | callus 10 |
|---|---|---|---|---|
| A  100% real (control) | 0.451 ± 0.007 | 0.429 ± 0.005 | 0.464 ± 0.008 | 0.510 ± 0.008 |
| B  90% real + 10% calibrated v5 | 0.461 ± 0.018 | 0.423 ± 0.011 | 0.464 ± 0.003 | 0.504 ± 0.005 |
| C  75% real + 25% calibrated v5 | 0.454 ± 0.004 | 0.424 ± 0.007 | 0.456 ± 0.002 | 0.505 ± 0.004 |
| D  75% real + 25% old v4 (renderer ablation) | 0.463 | 0.411 | 0.459 | 0.509 |
| H  75% real + 25% hard-case v5 | 0.429 | 0.415 | 0.453 | 0.505 |
| T  75% real + 25% failure-targeted v5 (LOSO, train only) | 0.442 | 0.414 | 0.452 | 0.499 |
| real-only callus 9 | 0.421 ± 0.017 | 0.371 ± 0.016 | 0.448 ± 0.007 | 0.497 ± 0.002 |
| real-only callus 3 | 0.445 ± 0.017 | 0.392 ± 0.007 | 0.436 ± 0.003 | 0.375 ± 0.007 |
| real-only callus 4 | 0.463 ± 0.011 | 0.403 ± 0.006 | 0.456 ± 0.002 | 0.492 ± 0.002 |
| real-only callus 9 + 3 | 0.454 ± 0.006 | 0.411 ± 0.009 | 0.464 ± 0.012 | 0.499 ± 0.007 |
| real-only callus 9 + 4 | 0.451 ± 0.008 | 0.386 ± 0.009 | 0.453 ± 0.014 | 0.506 ± 0.006 |
| real-only callus 3 + 4 | 0.480 ± 0.005 | 0.424 ± 0.004 | 0.470 ± 0.012 | 0.492 ± 0.004 |
| + synthetic callus 9 | 0.426 ± 0.003 | 0.369 ± 0.006 | 0.430 ± 0.008 | 0.501 ± 0.001 |
| + synthetic callus 3 | 0.438 ± 0.003 | 0.399 ± 0.004 | 0.439 ± 0.002 | 0.410 ± 0.010 |
| + synthetic callus 4 | 0.441 ± 0.024 | 0.390 ± 0.007 | 0.428 ± 0.017 | 0.499 ± 0.006 |
| + synthetic callus 9 + 3 | 0.445 ± 0.009 | 0.414 ± 0.007 | 0.468 ± 0.005 | 0.506 ± 0.003 |
| + synthetic callus 9 + 4 | 0.444 ± 0.013 | 0.395 ± 0.024 | 0.438 ± 0.024 | 0.507 ± 0.002 |
| + synthetic callus 3 + 4 | 0.473 ± 0.014 | 0.419 ± 0.010 | 0.468 ± 0.005 | 0.495 ± 0.007 |

Rule (fixed before results): a gain counts only if the seed-mean difference is larger than the run-to-run noise (~0.003-0.006 sd for these recipes) and holds in the paired comparison; otherwise it is reported as within noise.
