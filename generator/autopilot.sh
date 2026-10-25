#!/usr/bin/env bash
# Autopilot (tmux window "auto" on hack04). Every 10 minutes: run the validation two-pass merge for any
# finished experiment that lacks one, then rewrite ~/psi_work/STATUS.md and figs/results_val.png.
# Validation only; never touches the test samples.
set -u -o pipefail
cd ~/psi_work
PY=~/venvs/psi/bin/python
$PY -c "import matplotlib" 2>/dev/null || nice -n 19 ~/venvs/psi/bin/pip install -q --disable-pip-version-check matplotlib
while true; do
  for s in runs/*/summary.json; do
    [ -f "$s" ] || continue
    d=$(dirname "$s"); name=$(basename "$d")
    [ -f "$d/merge_val.json" ] || [ -f "$d/merge_val.failed" ] && continue
    ch=$($PY -I -c "import json, sys; print(json.load(open(sys.argv[1]))['channels'])" "$s")
    echo "=== $(date +%F_%T) two-pass merge on validation for $name ($ch)"
    CUDA_VISIBLE_DEVICES= nice -n 19 $PY -I scripts/merge_passes.py --preds "$d/preds" --tag "$name" --samples 1,2 \
      --channels "$ch" --fine 3 --coarse 6 --area-thr 30000,50000,100000 --out "$d/merge_val.json" | tail -2 \
      || touch "$d/merge_val.failed"
  done
  CUDA_VISIBLE_DEVICES= nice -n 10 $PY -I scripts/report.py && echo "=== $(date +%F_%T) STATUS.md updated"
  sleep 600
done
