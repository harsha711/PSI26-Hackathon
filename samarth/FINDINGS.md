# Samarth's findings (PSI26, Team 4)

Snapshot: Sat Oct 24, ~1:15 am EDT. Everything here uses the **team split and metric from the `harsha` branch**: DEV 9,3,4 · VAL 1,2 · TEST 5,7,8,11 (once, at the end) · SPARE 6,10. AP = TP / (TP + FP + FN), the Cellpose definition. Size bins are < 5k / 5k–100k / > 100k native px².

## TL;DR
1. **I built a second synthetic generator**, a layered painter with SynthSeg-style randomization, as a complement to Harsha's renderer. I sized it from measurements of real callus and audited it against real tiles.
2. **Our scorer agrees with Harsha's.** Stock PolyT 6× on callus 1: AP@0.5 **0.137** / AP@0.75 **0.090** / recall S/M/L 0.02/0.13/0.49. Harsha, VAL 1+2: 0.135 / 0.089 / 0.01/0.11/0.64.
3. **A first difficulty probe** (tiny, 20 tiles, so treat it as preliminary): stock Cellpose scores **0.31** on our synthetic tiles. On Harsha's sets it scores 0.34–0.35 for his synthetic and 0.53–0.71 for naive, and real DEV tiles score 0.155–0.17. Our tiles seem a little closer to real difficulty, but are still too easy. The full 300-tile probe is queued.
4. **Watch out:** `callus.ply` label **525** is the tissue envelope. Any slicer must drop it; mine now does it generically, by dropping labels that contain other cells' centroids.
5. **Not yet known:** whether my synthetic data beats `real_only_polyt` (0.385). Job 2 trains ft_real / ft_synth / ft_mix on DEV and scores on VAL.

## Measured facts about the real callus data (DEV/SPARE only; VAL/TEST not used for fitting)
- **Three processing groups**, by mask dtype and image offsets: **A** = {9, 10} raw, camera offset ~2,000 · **B** = {1–5, 8, 11} background-subtracted (min 0) · **C** = {6, 7} uint16 masks, min 0. So callus_9 (the tutorial sample) is *not* typical. **Note:** VAL (1,2) is all group B and TEST has no group A, a limitation to state.
- **Nuclei are rarely visible:** a DAPI blob ≥ 300 px appears in only **4–7 %** of cells (callus 9: 2 % small, 3 % medium, 17 % large; callus 1: 2 / 4 / 5 %). The blob median is ~5.5 µm at 0.108 µm/px, and nuclei sit near the wall (relative depth 0.2–0.4).
- **PolyT is brightest at the wall and fades inward in large cells** (callus 9: 0.40 → 0.22 over 25 px at 3×); small cells are evenly filled. **PolyT inside nuclei is 1.8–4.3× the rim**, so nuclei glow in PolyT too.
- **Neighbouring cells look alike:** per-cell PolyT brightness correlates 0.70–0.90 between neighbours, so a smooth tissue-wide field matters more than per-cell noise.
- **No sharp DAPI wall line on average** (ring/interior ≈ 1.0), although callus 9 shows thin bright walls in places.
- **Cell shape at 3×:** median equivalent diameter 38–45 px, 95th percentile ~130 px; median aspect ratio ~2, 90th percentile ~4; often non-convex (solidity p10 0.74).
- **Transcripts use the image pixel grid:** x = column, y = row. 97–99.9 % land on mask cells. The same 550-gene panel is used in every sample.
- **Meshes:** leaf/im/root/sam units are µm (the leaf_1 mesh is 291 µm wide, matching its stack); callus.ply is in voxels (Harsha: ~0.39 µm). The `signal` vertex field is constant 1.0, so it's useless. `tutorial.ply` is the root mesh.

## The generator (`psi/`)
- **Geometry** (`geometry.py`):
  - Vectorized mesh slicing, 0.15 s per section on the root mesh.
  - Each mesh is auto-calibrated (`calibrate()`) so its cells land on the same size distribution, whatever the units.
  - Random size + stretch draws, calibrated on root so cell size and aspect quantiles match real callus.
  - A sliver filter, plus the envelope filter.
  - Sources: callus 55 %, leaf ×4, im ×6, sam ×2, root.
- **Appearance** (`render.py`), 12 switchable layers for ablations:
  - tissue field, per-cell brightness
  - soft cytoplasm rim (measured profile)
  - soft texture, dark inclusions
  - rare off-centre nuclei that glow in both channels
  - optional DAPI wall glow
  - **gap fill** (real tissue never shows dark gaps between cells)
  - debris distractors, blur
  - camera noise in both intensity regimes (raw offset vs background-subtracted)
  - **20 % "wild" samples** (SynthSeg mix)
- **Audit** (`analyze.py`) measures the same statistics on synthetic and real tiles. v1.3 vs real callus 9 / 1 (p10 / median / p90):

| statistic | synthetic v1.3 | real callus 9 | real callus 1 |
|---|---|---|---|
| PolyT wall / 10 px inside | 1.06 / 1.34 / 1.95 | 0.82 / 1.24 / 1.68 | 0.97 / 1.46 / 1.78 |
| per-tile median cell size (px) | 29 / 40 / 68 | 28 / 36 / 98 | 32 / 41 / 98 |
| cell brightness CV | 0.30 / 0.49 / 0.72 | 0.28 / 0.39 / 0.63 | 0.33 / 0.47 / 1.09 |
| DAPI–PolyT correlation | 0.42 / 0.66 / 0.83 | 0.41 / 0.70 / 0.92 | 0.54 / 0.91 / 0.99 |

  - v1 had rim contrast twice the real value (1.92, p90 4.2). That's fixed.
  - The big-cell tail is still short; the callus mesh should fix it.
  - Figures: `figs/`.
- **Output format:** `<id>_img.tif` (H, W, 2) float32 [PolyT, DAPI] + `<id>_img_masks.tif` + `<id>.json` (seed, mesh, plane, every parameter). Regenerating with the same (seed, index) gives bit-identical files. 500 tiles take ~40 s on 8 cores.

## Research takeaways (full notes in `research/notes/`)
- **Sim-to-real (SynthSeg, domain randomization, SimGAN):**
  - Shape randomization mattered most (SynthSeg: −4.3 Dice without it), then the uneven-brightness field (−3.7).
  - Mixing narrow and wild samples beat matching the real look exactly (by 2.6).
  - Unlabeled distractors were the strongest robotics ingredient; noise was the weakest.
  - Structured randomization beat uniform and saturates at ~10k images.
  - 5–20 % real in a mix gave the biggest gains, and pretrain-then-fine-tune leans better.
  - SimGAN is too unstable for the weekend.
- **Fine-tuning recipe (cpsam):** run length = `n_epochs × nimg_per_epoch`. `bsize` is fixed at 256. `train_seg` normalizes each crop and drops tiles with fewer than `min_train_masks`. The `bfloat16` default is slow on a T4; Harsha also found fp32 faster there. Always start from fresh `cpsam_v2`.
- **Realism layer spec:**
  - Plant MERSCOPE sections are ~10 µm thick, so nuclei are often missed (fit to our measured 4–7 %).
  - At 0.108 µm/px optical blur is ~1 px, so the biology layers matter more than the optics.
  - DAPI wall glow comes from phenolic autofluorescence.
- **Eval protocol extras** (reported alongside the team AP):
  - An ignore rule: a prediction lying mostly on unannotated pixels is not counted as FP.
  - A block-bootstrap CI.
  - Paired comparison: a model is called "better" only if all VAL samples agree in sign.

## ⚠ Team decision needed: three different splits exist
| Branch | Callus TEST | Callus train / dev | Notes |
|---|---|---|---|
| `harsha` | **5, 7, 8, 11** | dev 9,3,4 · val 1,2 · spare 6,10 | fixed first (random draw, seed 2026, before results) |
| `synthetic-pipeline` (Adit) | **3, 4, 8, 11** | train 1,2,5,6,7,9,10 | 4× scale; also im / nodule / leaf splits |
| `samarth` (this) | 5, 7, 8, 11 | = harsha's | adopted harsha's split on Oct 24 |

Adit's test samples 3 and 4 are Harsha's dev samples (real training crops), and Harsha's test samples 5 and 7 are in Adit's train set. **Results from the two pipelines can't be compared, and a merged final test would leak.** Proposal: everyone uses Harsha's split, the oldest one, fixed before any results. It's also what my numbers use. Adit's other-organ splits (im, nodule, leaf) don't conflict and can stay.

Adit's pipeline is very close to mine (procedural generator, mesh sections, realism ablations). His extras: ABC calibration on real crops, a tile-seam/stitching layer, transcripts as a channel, and other organs. Worth merging generators rather than running three in parallel.

## How this fits with Harsha's pipeline
| | Harsha (`harsha` branch) | Samarth (this folder) |
|---|---|---|
| Geometry | recursive-division tissue generator + callus.ply sections | slices of **all** meshes (callus, leaf, im, sam, root), auto-calibrated + size/stretch randomization |
| Appearance | render_v1 / v2b (frozen), naive ablation renderer, calibrated "ranged set" planned | layered painter with measured layers + SynthSeg wild mix + regime switch |
| Realism check | `stat_range_check`, difficulty probe | `analyze.py` audit, same difficulty probe |
| Training | T4, batch 1, ~1 h per arm, overnight queue | bigger GPU (batch 8): fast arms on the same split and metric |

**Proposed division of work:**
- Add my synthetic set as one more arm next to Harsha's (`ours_plus_real` vs `synth_plus_real` vs `naive_plus_real`), on the same VAL.
- I can run extra arms quickly: mixing ratios 10/20/50 % real, wild share, dataset size. That answers "what kind of synthetic data helps".
- The final TEST run happens once, with frozen settings chosen together.

## Files
- `research/DIRECTIONS.md`: every approach tried or considered, with status.
- `research/RESULTS.md`, `BACKLOG.md`, `QUEUE.md`.
- `psi/`: generator, audit, scorer, Cellpose wrappers, split.
- `figs/`: real vs synthetic side-by-sides and contact sheets; measurement plots.
- `claude/`: the Claude Code agents and skills used for this research (realism-expert, scout, skeptic + playbooks).
