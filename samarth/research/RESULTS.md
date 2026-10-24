# Results log

Every finished run goes here, good or bad. Use the entry format in `.claude/skills/eval-protocol/SKILL.md` §5.
Scores come from the held-out **test** strip only after a run is final; use **val** while tuning.

<!-- R01 will be the stock Cellpose baseline. -->

## G01 Generator v1 built  (2026-10-24, Mac M4, no GPU)
- Code: `psi/measure.py`, `psi/geometry.py`, `psi/render.py`, `psi/make_dataset.py`, `psi/viz.py`
- **Measure:** ~10 s per callus sample. Results in outputs/measure/callus_{9,1}.json + PNG.
- **Geometry:** vectorized slicing, 0.15 s per section (root mesh). Calibrated size/stretch.
  - Synthetic eqd p5/25/50/75/95 ≈ 19/29/43/60/104 vs real 19–23/28–34/38–45/53–62/128–133 (working px).
  - Aspect p50/90 ≈ 1.95/3.4 vs real 2.0/3.9–4.2.
  - Gaps: the large-cell tail is short, and the root mesh makes regular cell rows unlike irregular callus.
- **Render:** 12 switchable layers.
- **Dataset:** 500 tiles (256², [PolyT, DAPI]) from 250 sections in **40 s with 8 workers** → outputs/synth/v1. Bit-exact reproducible from (seed, index).
- **Visual check:** outputs/samples/v1*.png.
  - Fixed after v1.0: dark gaps between cells, salt-and-pepper texture, rims too soft.
  - Remaining: root-mesh geometry, inclusions look like small sharp dots, real DAPI differs more from PolyT than ours.
- **Verdict:** a plausible v1, ready for a first fine-tune once GPU time is available. Not yet scored.

## G02 Generator v1.3, audited against real tiles  (2026-10-24)
- Audit tool: `psi/analyze.py` (same statistics on synthetic tiles and on 150 real working-scale tiles each from callus_9 / callus_1; values are p10 / median / p90).
- Fixes from the v1 audit:
  - softer rims (floor 0.45–0.9)
  - bigger size tail ((1.5, 4.0), p = 0.35)
  - tiles must be ≥ 80% tissue
  - nucleus rate not widened in wild mode, capped at 25%
- Dataset: 598 tiles from 300 sections in 70 s (8 workers) → outputs/synth/v1.3. No broken tiles.

| statistic | v1 synth | **v1.3 synth** | real callus_9 | real callus_1 |
|---|---|---|---|---|
| PolyT wall / 10 px inside | 1.19 / **1.92** / 4.24 | 1.06 / **1.34** / 1.95 | 0.82 / 1.24 / 1.68 | 0.97 / 1.46 / 1.78 |
| edge contrast | 1.14 / 1.72 / 3.00 | 1.04 / 1.31 / 2.02 | 0.85 / 1.55 / 2.45 | 1.05 / 1.66 / 2.34 |
| per-tile median cell eqd | 28 / 37 / **57** | 29 / 40 / **68** | 28 / 36 / 98 | 32 / 41 / 98 |
| tissue fraction | 0.66 / 0.87 / 0.96 | 0.83 / 0.92 / 0.97 | 0.89 / 1.00 / 1.00 | 0.80 / 1.00 / 1.00 |
| cell brightness CV | 0.31 / 0.47 / 0.69 | 0.30 / 0.49 / 0.72 | 0.28 / 0.39 / 0.63 | 0.33 / 0.47 / 1.09 |
| DAPI–PolyT corr | 0.49 / 0.73 / 0.89 | 0.42 / 0.66 / 0.83 | 0.41 / 0.70 / 0.92 | 0.54 / 0.91 / 0.99 |

- Verdict:
  - **The rim/edge contrast is now in the real range** (it was ~2× too strong, the worst flaw).
  - The big-cell tiles improved but are still short (68 vs 98). The real fix is the callus mesh.
  - Edge contrast is now slightly *below* real (1.31 vs 1.55–1.66). That's acceptable; it makes training harder, not easier.
  - The nucleus-fraction statistic was dropped from the table: the per-tile Otsu detector is unreliable (it flags bright cytoplasm on real tiles too).
- Visible leftovers (outputs/samples/v1.3_contact_sheet.png):
  - ~5% of tiles are so blotchy that cells are hard to see.
  - Inclusions still look like small sharp dots.
  - Some cells are strongly green-only or magenta-only.
