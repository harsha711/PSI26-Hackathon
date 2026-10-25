#!/usr/bin/env bash
# Unattended queue (tmux window "merge" on hack04): two-pass merge tuning on the validation
# samples, for each input as soon as the baseline has written its predictions. CPU only.
set -u
cd ~/psi_work
py() { CUDA_VISIBLE_DEVICES="" nice -n 19 ~/venvs/psi/bin/python -I "$@"; }
for ch in polyt dapi polyt+dapi; do
  [ -f "baseline/merge_val_${ch}.json" ] && { echo "merge $ch already done"; continue; }
  until [ -f "baseline/preds/callus_2_${ch}_f8.tif" ]; do sleep 30; done
  sleep 10
  echo "=== $(date +%F_%T) merge $ch on validation"
  py scripts/merge_passes.py --preds baseline/preds --samples 1,2 --channels "$ch" \
     --fine 2,3 --coarse 6,8 --area-thr 30000,50000,100000,200000 --out "baseline/merge_val_${ch}.json"
done
echo "=== $(date +%F_%T) merge queue done"
