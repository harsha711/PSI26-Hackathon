# All sprint results in one place (state 2026-10-24 22:50 EDT)

Official metric = strict team evalkit (`team_eval.py`), two-pass inference (3x + 6x), all 4 VAL samples
(callus 1, 2, 6, 10), AP@0.5 unless stated. Lenient = our `evaluate.py` on the 18 VAL crops (diagnostic only).
Every model: init cpsam, DAPI + PolyT, 100 epochs x 100 patches = 10,000 optimizer steps; synthetic patches
replace real ones (same budget). Seeds 0-2; paired = same seed. TEST never touched. Full tables:
`tables/sprint_report.md`; curve: `figs/annotation_efficiency.png`.

## Bottom line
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
| T 25% failure-targeted v5 | 1 of 3 | 0.463 | 0.228 | 0.428 | 0.471 | -0.015 (seeds 0-1 running; section 8) |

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
| 0 | 0.472 | pending | pending | pending |
| 1 | 0.474 | pending | pending | pending |
| 2 | 0.478 | 0.463 | -0.015 | -0.008 |

## 9. Pending
| Arm | Where | Expected |
|---|---|---|
| T failure-targeted 25%, seeds 0 and 1 | H100 hold 1536616 (43 / 39 min in at 22:45) | ~23:00-23:15 |
| Second H100 hold 1539999 | queued | Slurm estimate Tue 27 Oct: not usable before judging |

## 10. GPU access (for planning more runs)
| QOS | Partition | Max time | Our account (`nwiai_gpu`) |
|---|---|---|---|
| `short_gpu` | `gpu_partners` (idle L40S / H200 / RTX 6000 Pro / A10) | 2 h | yes (all sprint arms ran here; ~25 min per model) |
| `gpu` | `gpu` (A30, A100, H100, L40) | 4 days | yes, but the pool is capped at 12 GPUs for all users and is full (next start ~Tue 27 Oct) |
| `scavenger_gpu` | `gpu_partners` | 4 days, preemptable | no: pilot granted on request via hpc.ncsu.edu Contact Us |
| `p_<group>_gpu` | `gpu_partners` | varies, highest priority | no: partner program (purchased nodes) |
