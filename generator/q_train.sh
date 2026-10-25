#!/usr/bin/env bash
# Unattended queue (tmux window "train" on hack04): wait for the baseline sweep to release the
# GPU, run a 2-minute smoke test of train_arms.py, then the overnight arms in arms_overnight.txt.
set -u
cd ~/psi_work
while pgrep -u "$USER" -f scripts/baseline_eval.py > /dev/null; do sleep 60; done
echo "=== $(date +%F_%T) baseline finished; smoke test"
if nice -n 5 ~/venvs/psi/bin/python -I scripts/train_arms.py --name smoke --channels polyt --real-dev 9 \
     --factor 3 --epochs 1 --nimg-per-epoch 8 --val 1 --eval-factors 6 --out runs_smoke; then
  echo "=== $(date +%F_%T) smoke test passed; starting overnight arms"
  bash scripts/run_chain.sh scripts/arms_overnight.txt
else
  echo "=== $(date +%F_%T) smoke test FAILED; not starting the overnight arms"
fi
echo "=== $(date +%F_%T) train queue done"
