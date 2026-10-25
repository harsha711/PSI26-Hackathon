# Validation results by recipe (callus 1+2 pooled)

_Written Sat 14:16 EDT by `pipeline/collect_results.py` from 31 finished runs (VM T4 16, Brev A100 15) plus the stock baseline. Data fetched: Brev A100 Sat 14:16 EDT; VM T4 Sat 14:16 EDT. Validation only; no test sample was read._

AP@0.5 = TP / (TP + FP + FN) at IoU ≥ 0.5 (the Cellpose definition, not COCO mAP). 3x = one pass at 3x downsampling. Two-pass = 3x + 6x merge at the run's best area threshold (30k / 50k / 100k px², chosen on validation). Mean ± sample sd over seeds, one run per seed; n = runs in the mean. Full table: `pipeline/results_val.csv`.

## Per recipe

| group | recipe | channels | seeds | two-pass AP@0.5 | 3x AP@0.5 |
|---|---|---|---|---|---|
| stock Cellpose-SAM (no fine-tuning) | stock_polyt+dapi | polyt+dapi | – | 0.179 (n=1) | 0.158 (n=1) |
| stock Cellpose-SAM (no fine-tuning) | stock_polyt | polyt | – | 0.170 (n=1) | 0.150 (n=1) |
| real only | real_only_polyt_5smp | polyt | 0 | 0.419 (n=1) | 0.401 (n=1) |
| real only | real_only_both_e60 | polyt+dapi | 0 | 0.411 (n=1) | 0.400 (n=1) |
| real only | real_only_both_5smp | polyt+dapi | 0 | 0.408 (n=1) | 0.394 (n=1) |
| real only | real_only_both | polyt+dapi | 0,1,2 (+1 duplicate) | 0.407 ± 0.011 (n=3) | 0.397 ± 0.013 (n=3) |
| real only | real_only_polyt | polyt | 0 | 0.399 (n=1) | 0.385 (n=1) |
| real only | real_only_dapi | dapi | 0 | 0.323 (n=1) | 0.309 (n=1) |
| synthetic only | synth_v2b_only_both | polyt+dapi | 0 | 0.290 (n=1) | 0.280 (n=1) |
| synthetic only | synth_cal_only_both | polyt+dapi | 0 | 0.287 (n=1) | 0.275 (n=1) |
| synthetic only | synth_v3_only_both | polyt+dapi | 0 | 0.247 (n=1) | 0.237 (n=1) |
| synthetic only | synth_only_polyt | polyt | 0 | 0.246 (n=1) | 0.236 (n=1) |
| synthetic + real, mixed | cal_plus_real_both_rf80m | polyt+dapi | 0 | 0.390 (n=1) | 0.380 (n=1) |
| synthetic + real, mixed | synth_v2b_plus_real_both | polyt+dapi | 0,1 | 0.381 ± 0.004 (n=2) | 0.371 ± 0.007 (n=2) |
| synthetic + real, mixed | synth_cal_plus_real_both | polyt+dapi | 0 | 0.380 (n=1) | 0.370 (n=1) |
| synthetic + real, mixed | synthrg_plus_real_polyt | polyt | 0 | 0.378 (n=1) | 0.365 (n=1) |
| synthetic + real, mixed | synth_v3_plus_real_both | polyt+dapi | 0,1,2 | 0.374 ± 0.002 (n=3) | 0.363 ± 0.001 (n=3) |
| synthetic + real, mixed | synth_v3g2_plus_real_both | polyt+dapi | 0,1,2 | 0.373 ± 0.013 (n=3) | 0.362 ± 0.013 (n=3) |
| synthetic + real, mixed | naive_plus_real_polyt | polyt | 0 | 0.369 (n=1) | 0.356 (n=1) |
| synthetic + real, mixed | synth_plus_real_polyt | polyt | 0 | 0.348 (n=1) | 0.335 (n=1) |
| synthetic + real, mixed | synth_plus_real_polyt_rf25 | polyt | 0 | 0.346 (n=1) | 0.335 (n=1) |
| two-stage (synthetic, then real) | cal_then_real_both | polyt+dapi | 0,1,2 | 0.431 ± 0.016 (n=3) | 0.419 ± 0.017 (n=3) |
| two-stage (synthetic, then real) | v2b_then_real_both | polyt+dapi | 0 | 0.422 (n=1) | 0.412 (n=1) |

## Paired seed differences vs real_only_both (same seed index)

Each cell: two-pass AP@0.5 difference (3x difference in brackets); "–" = two-pass pending. Reference runs: seed 0 = real_only_both_brev (Brev A100), seed 1 = real_only_both_s1b (Brev A100), seed 2 = real_only_both_s2 (Brev A100). Recipes with at least 2 seeds and the same channels.

| recipe − real_only_both | seed 0 | seed 1 | seed 2 | mean ± sd, two-pass | > 0 | mean ± sd, 3x | > 0 |
|---|---|---|---|---|---|---|---|
| synth_v2b_plus_real_both | -0.028 (-0.026) | -0.016 (-0.017) |  | -0.022 ± 0.008 (n=2) | 0/2 | -0.021 ± 0.006 (n=2) | 0/2 |
| synth_v3_plus_real_both | -0.040 (-0.038) | -0.019 (-0.020) | -0.041 (-0.043) | -0.033 ± 0.012 (n=3) | 0/3 | -0.034 ± 0.012 (n=3) | 0/3 |
| synth_v3g2_plus_real_both | -0.048 (-0.046) | -0.007 (-0.005) | -0.048 (-0.051) | -0.034 ± 0.024 (n=3) | 0/3 | -0.034 ± 0.025 (n=3) | 0/3 |
| cal_then_real_both | +0.038 (+0.036) | +0.031 (+0.031) | +0.003 (+0.000) | +0.024 ± 0.018 (n=3) | 3/3 | +0.022 ± 0.020 (n=3) | 3/3 |

Second reference for the same seed (other runs of the reference recipe): synth_v2b_plus_real_both seed 0 − real_only_both (VM T4): -0.031 (-0.027); synth_v3_plus_real_both seed 0 − real_only_both (VM T4): -0.043 (-0.040); synth_v3g2_plus_real_both seed 0 − real_only_both (VM T4): -0.051 (-0.048); cal_then_real_both seed 0 − real_only_both (VM T4): +0.035 (+0.035).

## New minus old geometry (synth_v3g2_plus_real_both − synth_v3_plus_real_both, same seed)

| new − old | seed 0 | seed 1 | seed 2 | mean ± sd, two-pass | > 0 | mean ± sd, 3x | > 0 |
|---|---|---|---|---|---|---|---|
| synth_v3g2_plus_real_both | -0.008 (-0.008) | +0.012 (+0.015) | -0.007 (-0.009) | -0.001 ± 0.011 (n=3) | 1/3 | -0.001 ± 0.013 (n=3) | 1/3 |

Runs: seed 0: synth_v3g2_plus_real_both − synth_v3_plus_real_both; seed 1: synth_v3g2_plus_real_both_s1 − synth_v3_plus_real_both_s1; seed 2: synth_v3g2_plus_real_both_s2 − synth_v3_plus_real_both_s2.

Pairing caveats: the two-stage and real-only recipes train on the same 87 real crops with the same seeded draws, so their pairs share sampling; mixed recipes draw from a different pool, so their pairing is by seed index only. Some pairs cross platforms (T4 vs A100); seed 0 of real_only_both on both platforms shows the size of that effect.

## Checks

- Queue files read: Brev A100 arms_brev_a.txt, arms_brev_b.txt, arms_brev_c.txt, arms_brev_d.txt; VM T4 arms_overnight.txt, arms_v2.txt, arms_v3.txt
- real_only_both seed 0: 2 runs (real_only_both_brev Brev A100, real_only_both VM T4); statistics use real_only_both_brev (Brev A100)
- Seed check from training-loss curves: runs of one recipe with different seeds differ by 0.109-0.191 per epoch (closest: cal_then_real_both_s1 vs cal_then_real_both_s2); same-seed pairs by 0.0007 (real_only_both vs real_only_both_brev). No seed replay found.
- real_only_both (VM T4): duplicate seed 0 of real_only_both: statistics use real_only_both_brev (Brev A100)
- Copies of runs on the other machine (counted once, as the original): cal_then_real_both (Brev A100): copy on VM T4: identical numbers; real_only_both_brev (Brev A100): copy on VM T4: identical numbers; real_only_both_s1b (Brev A100): copy on VM T4: identical numbers; real_only_both_s2 (Brev A100): copy on VM T4: identical numbers.
- Excluded: real_only_both_s1 (Brev A100): invalid: --seed 1 started before the seed fix, so it replayed seed 0; killed (valid seed 1 = _s1b).
- Not in the table yet: calg2_only_both (Brev A100): no summary.json yet (training, or stopped); synth_cal_plus_real_both_e60 (Brev A100, VM T4): no summary.json yet (training, or stopped); synth_v3edge_plus_real_both (Brev A100): no summary.json yet (training, or stopped); synth_v3g2_only_both (Brev A100): no summary.json yet (training, or stopped).
