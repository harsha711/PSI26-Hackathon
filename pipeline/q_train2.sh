#!/usr/bin/env bash
# Training queue v2 (tmux window "train" on hack04): smoke-test the synthetic + cached-flows path on
# 8 pairs (train only), then run arms_v2.txt one after another.
set -u
cd ~/psi_work
echo "=== $(date +%F_%T) smoke test v2 (8 synthetic pairs, train only)"
if nice -n 5 ~/venvs/psi/bin/python -I scripts/train_arms.py --name smoke2 --channels polyt \
     --synth data/synth_tissue:8 --factor 3 --epochs 1 --nimg-per-epoch 4 --skip-eval --out runs_smoke; then
  echo "=== $(date +%F_%T) smoke test v2 passed; starting arms_v2"
  bash scripts/run_chain.sh scripts/arms_v2.txt
else
  echo "=== $(date +%F_%T) smoke test v2 FAILED; arms not started"
fi
echo "=== $(date +%F_%T) train queue done"
