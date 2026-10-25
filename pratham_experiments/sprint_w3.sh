#!/bin/bash
# Sprint, unified driver (2026-10-24 ~19:55, after the user freed the H100 hold): replaces sprint_w1/w2.sh with
# the user's priority order. Arms already done or running are skipped (arm() checks results, squeue, hold slots).
#  1. one-specimen annotation efficiency: callus 3, 9, 4 x {real-only, +25% v5 calibrated on that specimen}, 3 seeds
#  2. phase 3 on all 3 specimens: C 25% v5 (3 seeds), B 10% v5, H 25% hard-case, D 25% old v4 (seed 0)
#  3. two-specimen subsets: real-only + 25% v5, 3 seeds
#  4. rule fixed earlier: the best of B / C / D / H at seed 0 (two-pass AP@0.5, VAL 1,2,6,10) gets seeds 1-2
CAPS=${CAPS:-"hold:5 rtx_6000_pro:3 l40s:5 h200:2 a10:2"}
source "$(dirname "$0")/sprint_lib.sh"
ALL=crops_callus_ds3/train
for s in 0 1 2; do
  for sub in c3 c9 c4; do
    arm sp_real_${sub}_s$s --train crops_sub/$sub --seed $s
    arm sp_cal25_${sub}_s$s --train crops_sub/$sub synth/cal_$sub --synth-share 0.25 --seed $s
  done
done
for s in 0 1 2; do arm sp_cal25_c934_s$s --train $ALL synth/cal_c934 --synth-share 0.25 --seed $s; done
arm sp_cal10_c934_s0 --train $ALL synth/cal_c934 --synth-share 0.10 --seed 0
arm sp_hard25_c934_s0 --train $ALL synth/cal_hard_c934 --synth-share 0.25 --seed 0
arm sp_old25_c934_s0 --train $ALL synth/mesh_plant_ds3 --synth-share 0.25 --seed 0
for s in 0 1 2; do
  for sub in c93 c94 c34; do
    arm sp_real_${sub}_s$s --train crops_sub/$sub --seed $s
    arm sp_cal25_${sub}_s$s --train crops_sub/$sub synth/cal_$sub --synth-share 0.25 --seed $s
  done
done
# wait for the seed-0 screen, then add seeds to the best mixture
for n in sp_cal10_c934_s0 sp_cal25_c934_s0 sp_old25_c934_s0 sp_hard25_c934_s0; do
  until [ -s runs_team/$n/summary.json ]; do sleep 60; done
done
best=$($PYL - <<'PY'
import json
arms = {"cal10": "sp_cal10_c934_s0", "cal25": "sp_cal25_c934_s0", "old25": "sp_old25_c934_s0", "hard25": "sp_hard25_c934_s0"}
sc = {k: json.load(open(f"runs_team/{n}/summary.json"))["val_1_2_6_10"]["two_pass_3_6"]["all_AP50"] for k, n in arms.items()}
import sys; print(" ".join(f"{k}={v:.4f}" for k, v in sc.items()), file=sys.stderr)
print(max(sc, key=sc.get))
PY
)
log "best mixture at seed 0: $best"
for s in 1 2; do
  case $best in
    cal10) arm sp_cal10_c934_s$s --train $ALL synth/cal_c934 --synth-share 0.10 --seed $s ;;
    old25) arm sp_old25_c934_s$s --train $ALL synth/mesh_plant_ds3 --synth-share 0.25 --seed $s ;;
    hard25) arm sp_hard25_c934_s$s --train $ALL synth/cal_hard_c934 --synth-share 0.25 --seed $s ;;
  esac
done
wait
log "w3 done"
