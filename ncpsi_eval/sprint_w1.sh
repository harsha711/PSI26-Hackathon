#!/bin/bash
# Sprint wave 1 (2026-10-24 ~19:00): arms that need no new renderer.
#   Phase 4 real-only: 1 and 2 labelled specimens (crops_sub/<subset>, symlinks to crops_callus_ds3/train), 3 seeds.
#     The 3-specimen point is the existing fr_real_e100_s0-2 (same recipe).
#   Phase 3 D: 75% real + 25% EXISTING mesh plant-aware synthetic (renderer ablation), seed 0.
#   Lenient evaluate.py for fr_real_e100_s0-2 (team evalkit already done).
# All arms: 10,000 optimizer steps (100 ep x 100 patches, batch 1), init cpsam, DAPI + PolyT. TEST untouched.
source "$(dirname "$0")/sprint_lib.sh"
for spec in c9:9 c3:3 c4:4 c93:9,3 c94:9,4 c34:3,4; do
  d=crops_sub/${spec%%:*}; rm -rf $d; mkdir -p $d
  for k in $(echo ${spec##*:} | tr , ' '); do ln -s $V/crops_callus_ds3/train/callus_${k}_y* $d/; done
  log "$d: $(ls $d | grep -c _img.tif) crops"
done
arm sp_old25_c934_s0 --train crops_callus_ds3/train synth/mesh_plant_ds3 --synth-share 0.25 --seed 0
for s in 0 1 2; do
  for sub in c9 c3 c4 c93 c94 c34; do arm sp_real_${sub}_s$s --train crops_sub/$sub --seed $s; done
done
for s in 0 1 2; do arm fr_real_e100_s$s; done
wait
log "wave1 done"
