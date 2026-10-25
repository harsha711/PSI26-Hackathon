# Inference engineering on our cpsam checkpoints (no retraining)

Strict team evalkit (native resolution, whole samples, pooled). An improvement here is inference engineering, not a synthetic-data gain. Seconds = network + mask building per sample (GPU noted per job log).

## fr_real_e100_s2 (VAL samples scored: [1, 2, 6, 10])

### VAL 1 + 2 (comparable with Adit / team)

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall small / medium / large | s per sample | Δ AP@0.5 vs two-pass |
|---|---|---|---|---|---|---|---|
| existing team two-pass (3x + 6x) | **0.441** | 0.223 | 0.79 | 0.50 | 0.15 / 0.51 / 0.92 | 18 | +0.000 |
| Adit multiscale (3x/6x/4x/2x merge) | **0.469** | 0.220 | 0.76 | 0.55 | 0.16 / 0.56 / 0.92 | 67 | +0.028 |
| multiscale + TTA | **0.462** | 0.231 | 0.76 | 0.54 | 0.16 / 0.55 / 0.94 | 121 | +0.021 |
| multiscale + TTA + CLAHE | **0.467** | 0.232 | 0.77 | 0.54 | 0.16 / 0.55 / 0.94 | 212 | +0.026 |

Reproduction check: team_eval.py stored two-pass AP@0.5 = 0.442 (ds2 + ds3 = 0.442).

### All 4 VAL (ours only; Adit trained on 6 + 10)

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall small / medium / large | s per sample | Δ AP@0.5 vs two-pass |
|---|---|---|---|---|---|---|---|
| existing team two-pass (3x + 6x) | **0.477** | 0.230 | 0.76 | 0.56 | 0.29 / 0.59 / 0.84 | 15 | +0.000 |
| Adit multiscale (3x/6x/4x/2x merge) | **0.491** | 0.223 | 0.73 | 0.60 | 0.31 / 0.63 / 0.84 | 59 | +0.014 |
| multiscale + TTA | **0.489** | 0.230 | 0.74 | 0.59 | 0.30 / 0.62 / 0.86 | 106 | +0.012 |
| multiscale + TTA + CLAHE | **0.493** | 0.232 | 0.75 | 0.59 | 0.31 / 0.62 / 0.86 | 184 | +0.015 |

Reproduction check: team_eval.py stored two-pass AP@0.5 = 0.478 (ds2 + ds3 = 0.468).

## fr_real_e200_s1 (VAL samples scored: [1, 2, 6, 10])

### VAL 1 + 2 (comparable with Adit / team)

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall small / medium / large | s per sample | Δ AP@0.5 vs two-pass |
|---|---|---|---|---|---|---|---|
| existing team two-pass (3x + 6x) | **0.458** | 0.218 | 0.77 | 0.53 | 0.20 / 0.54 / 0.94 | 28 | +0.000 |
| Adit multiscale (3x/6x/4x/2x merge) | **0.472** | 0.214 | 0.72 | 0.58 | 0.21 / 0.59 / 0.95 | 110 | +0.014 |
| multiscale + TTA | **0.483** | 0.228 | 0.74 | 0.58 | 0.19 / 0.59 / 0.95 | 195 | +0.024 |
| multiscale + TTA + CLAHE | **0.482** | 0.234 | 0.75 | 0.58 | 0.19 / 0.59 / 0.95 | 336 | +0.024 |

Reproduction check: team_eval.py stored two-pass AP@0.5 = 0.458 (ds2 + ds3 = 0.463).

### All 4 VAL (ours only; Adit trained on 6 + 10)

| Inference | AP@0.5 | AP@0.75 | precision | recall | recall small / medium / large | s per sample | Δ AP@0.5 vs two-pass |
|---|---|---|---|---|---|---|---|
| existing team two-pass (3x + 6x) | **0.476** | 0.222 | 0.73 | 0.58 | 0.32 / 0.60 / 0.86 | 21 | +0.000 |
| Adit multiscale (3x/6x/4x/2x merge) | **0.482** | 0.215 | 0.70 | 0.61 | 0.33 / 0.64 / 0.87 | 81 | +0.006 |
| multiscale + TTA | **0.491** | 0.222 | 0.71 | 0.61 | 0.33 / 0.64 / 0.87 | 143 | +0.015 |
| multiscale + TTA + CLAHE | **0.494** | 0.226 | 0.71 | 0.62 | 0.34 / 0.64 / 0.86 | 247 | +0.018 |

Reproduction check: team_eval.py stored two-pass AP@0.5 = 0.476 (ds2 + ds3 = 0.466).

