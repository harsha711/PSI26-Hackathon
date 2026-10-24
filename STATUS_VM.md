# Team 4 pipeline status (auto-generated)
_Updated Fri 22:14 EDT (02:14 UTC) by scripts/report.py every 10 min. Validation = callus 1+2; test is untouched._

## Validation results

| experiment | inference | AP@0.5 | AP@0.75 | recall small | recall medium | recall large |
|---|---|---|---|---|---|---|
| stock (polyt) | 3x | 0.150 | 0.070 | 0.02 | 0.18 | 0.45 |
| stock (polyt) | 6x | 0.135 | 0.089 | 0.01 | 0.11 | 0.64 |
| stock (polyt) | two-pass 3x+6x >=30k | 0.170 | 0.087 | 0.02 | 0.19 | 0.70 |
| stock (polyt+dapi) | 3x | 0.158 | 0.073 | 0.04 | 0.20 | 0.22 |
| stock (polyt+dapi) | 6x | 0.136 | 0.085 | 0.01 | 0.13 | 0.42 |
| stock (polyt+dapi) | two-pass 3x+6x >=30k | 0.179 | 0.093 | 0.04 | 0.21 | 0.45 |

## Headline comparisons (3x single pass; then best two-pass)

- (waiting for experiments to finish)

## Machine and queue

```
time 2026-10-24 02:14 UTC | load 2.85 9.09 15.10 | disk-wait pressure avg10=1.26 | RAM free 4039 MB
gpu (MiB used, util): 5193 MiB, 100 %
tmux psi: auto=running  train=running  baseline=running  probe=running
other users rsync streams: 0

[training queue]
  [smoke] VAL [1] f=6: AP50=0.135 AP75=0.091 recall50 S/M/L=0.02/0.13/0.49
  === 2026-10-24_01:15:11 smoke test passed; starting overnight arms
  === 2026-10-24_01:15:12 START --name real_only_polyt --channels polyt --real-dev 9,3,4 --factor 3 --epochs 30 --nimg-per-epoch 100 --val 1,2 --eval-factors 3,6
  === 2026-10-24_01:31:37 smoke test v2 (8 synthetic pairs, train only)
  training pairs: {'data/synth_tissue:8': 8} (loaded in 41s); real fraction per epoch: 0.0
  trained in 28.0 min, peak GPU 8.5 GB, loss 2.768 -> 2.768; saved runs_smoke/smoke2/models/smoke2
  === 2026-10-24_02:07:51 smoke test v2 passed; starting arms_v2
  === 2026-10-24_02:07:51 START --name synth_only_polyt --channels polyt --synth data/synth_tissue:300 --synth data/synth_sections:300 --factor 3 --epochs 30 --nimg-per-epo

[synthetic sets]  pairs (flows cached)
  naive_realgeom    200 (0)
  naive_sections    300 (0)
  naive_tissue      300 (0)
  synth_realgeom    200 (0)
  synth_sections    300 (0)
  synth_tissue      300 (8)
  synth_v2b_sections  300 (0)
  synth_v2b_tissue  300 (0)

[validation results: callus 1+2 pooled]
  stock cellpose, PolyT 3x       AP50 0.150  AP75 0.070  recall S/M/L 0.02/0.18/0.45
  stock cellpose, PolyT 6x       AP50 0.135  AP75 0.089  recall S/M/L 0.01/0.11/0.64

[side jobs]
  cache warm-up: [ 2641s] img 4 dapi 3x
  cache warm-up: [ 2641s] done
  synthetic builds: === 2026-10-24_02:08:17 synth_realgeom + naive_realgeom
  synthetic builds: === 2026-10-24_02:10:19 synth builds done
  renderer v2 agent: polyt.wallband(0-2)-inner(4-8)   -0.016.. 0.128   0.069.. 0.268   0.058.. 0.284   0.087   0.079        5/7
  renderer v2 agent: render time per 1024^2 (mean, max s): v1 (0.5793517771221343, 1.1613240242004395), v2 (0.6932168233962286, 1.4092090129852295)
```
