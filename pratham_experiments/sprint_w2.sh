#!/bin/bash
# Sprint wave 2: synthetic arms, each launched as soon as its calibrated set exists (sprint_synth.sh).
# All arms: 10,000 steps (100 ep x 100 patches), init cpsam, DAPI + PolyT; synthetic patches REPLACE real ones.
#   Phase 3 (3 specimens): B = 10% v5, C = 25% v5 (seeds 0-2; also the 3-specimen phase-4 point),
#     hard-case 25% (seed 0). D = 25% old v4 is in wave 1. Rule fixed now: the best of B / C / D / hard at
#     seed 0 (two-pass AP@0.5, VAL 1,2,6,10) gets seeds 1-2.
#   Phase 4: real + 25% v5 calibrated on the same 1-2 specimens, 3 seeds per subset.
source "$(dirname "$0")/sprint_lib.sh"
wait_set() { until [ -s synth/$1/synth_manifest.json ]; do sleep 60; done; }

wait_set cal_c934
arm sp_cal25_c934_s0 --train crops_callus_ds3/train synth/cal_c934 --synth-share 0.25 --seed 0
arm sp_cal10_c934_s0 --train crops_callus_ds3/train synth/cal_c934 --synth-share 0.10 --seed 0
for s in c9 c3 c4 c93 c94 c34; do
  wait_set cal_$s
  arm sp_cal25_${s}_s0 --train crops_sub/$s synth/cal_$s --synth-share 0.25 --seed 0
done
wait_set cal_hard_c934
arm sp_hard25_c934_s0 --train crops_callus_ds3/train synth/cal_hard_c934 --synth-share 0.25 --seed 0
for seed in 1 2; do
  arm sp_cal25_c934_s$seed --train crops_callus_ds3/train synth/cal_c934 --synth-share 0.25 --seed $seed
  for s in c9 c3 c4 c93 c94 c34; do
    arm sp_cal25_${s}_s$seed --train crops_sub/$s synth/cal_$s --synth-share 0.25 --seed $seed
  done
done
wait

log "phase 3 screen (seed 0, two-pass AP@0.5 on VAL 1,2,6,10)"
best=$($PYL - <<'PY'
import json, os
arms = {"sp_cal10_c934_s0": "cal10", "sp_cal25_c934_s0": "cal25", "sp_old25_c934_s0": "old25", "sp_hard25_c934_s0": "hard25"}
sc = {}
for n, k in arms.items():
    f = f"runs_team/{n}/summary.json"
    if os.path.exists(f):
        sc[k] = json.load(open(f))["val_1_2_6_10"]["two_pass_3_6"]["all_AP50"]
import sys
print(" ".join(f"{k}={v:.4f}" for k, v in sc.items()), file=sys.stderr)
print(max(sc, key=sc.get))
PY
)
log "best mixture at seed 0: $best"
case $best in
  cal10) for seed in 1 2; do arm sp_cal10_c934_s$seed --train crops_callus_ds3/train synth/cal_c934 --synth-share 0.10 --seed $seed; done ;;
  old25) for seed in 1 2; do arm sp_old25_c934_s$seed --train crops_callus_ds3/train synth/mesh_plant_ds3 --synth-share 0.25 --seed $seed; done ;;
  hard25) for seed in 1 2; do arm sp_hard25_c934_s$seed --train crops_callus_ds3/train synth/cal_hard_c934 --synth-share 0.25 --seed $seed; done ;;
esac
wait
log "wave2 done"
