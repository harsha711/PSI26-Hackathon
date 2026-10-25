# Using other organs to improve callus

Branch `synthetic-pipeline-organs`, built on `synthetic-pipeline`. Final candidate, metric and splits: see RESULTS.md.
Everything here ran on the team VM (Tesla T4, 16 GB RAM).

## Idea
Callus has only 5 labelled training samples. The other organs add real labelled cells with a different look:
| organ | labelled images | stain | crops used |
|---|---|---|---|
| leaf | 2 | **PolyT** (same as callus) + DAPI | 120 |
| im | 14 | cell wall / DAPI | 70 |
| sam | 2 | cell wall | 40 |
| nodule | 3 | DAPI + cell wall (RGB) | 38 |
| root | 5 (3D stacks, 3 z-slices each) | cell wall | 40 |

Each organ is rescaled so that its median cell area matches callus at the 3x training scale (callus median: 10,795
native px^2). Crops are 512 px with >= 30% foreground and >= 5 cells; the stain goes in the PolyT channel.
Synthetic pairs (GAN-refined, `refined_v1_sections`) are rescaled from 4x to 3x and cropped to 512 px.

## Code (`team_arms/scripts/`)
| file | what it does |
|---|---|
| `build_multiorgan.py` | builds the organ crops (`--out data/organs`) and the 3x synthetic pairs (`--synth-src ... --out data/syn3x`); reads huge or compressed TIFFs in windows (the leaf masks are 16 GB when decoded) |
| `organs_two_stage.sh` | stage 1: synthetic + organs from stock Cellpose-DINO; stage 2: real callus |
| `organs_chain.sh` | adit_v3 + organ-trained model ensemble; mixed fine-tune of adit_v3 (70% callus, 30% synthetic + organs) |
| `improve_callus.sh` | the same mixed fine-tune for **any** model: `scripts/improve_callus.sh /path/to/model.pt NAME` |

## Results (callus validation 1 + 2, AP@0.5, single pass at 3x)
| model | warm-up alone (no callus labels) | after callus fine-tune |
|---|---|---|
| adit_v3: synthetic → callus (100 epochs) | 0.195 | **0.441** |
| **synthetic + other organs → callus (40 epochs)** | **0.295** | 0.436 |
| real callus only | — | 0.431 |

- The other organs make by far the best warm-up: 0.295 without a single callus label, vs 0.195 with synthetic only.
- After the callus fine-tune both end at the same level (0.436 vs 0.441, within seed noise; 40 vs 100 epochs).

Starting from the final model adit_v3 (quick mode: plain image, no TTA, full adit_v2 merge; AP@0.5, callus_1 / callus_2):
| model | AP@0.5 | per sample |
|---|---|---|
| **adit_v3** | **0.478** | 0.514 / 0.440 |
| adit_v3 + organ-trained model (averaged) | 0.475 | 0.507 / 0.442 |
| organ-trained model alone | 0.474 | 0.505 / 0.441 |
| adit_v3 fine-tuned on 70% callus + 30% synthetic & organs (30 epochs) | 0.468 | 0.507 / 0.428 |
| adit_v3 + that fine-tuned model (averaged) | 0.479 | 0.518 / 0.438 |

Single pass at 3x, the mixed fine-tune scores 0.438 (adit_v3: 0.441).
**Conclusion:** other organs give a much better warm-up, but none of the ways we tried to use them beats adit_v3 on
callus: every result is within about +-0.005 of it and no variant improves both validation samples.
adit_v3 stays the final model.

## Shareable model: adit_v4
The organ-trained model (synthetic + organs warm-up, then callus) is packaged as **adit_v4**: `final_candidate_v4/`
(card, predict.py, README) and `/tmp/psi26_models/adit_v4.zip` on the team VM. Same pipeline as adit_v3.

Logs: `team_arms/final/organs/`.
