#!/usr/bin/env bash
# Final TEST evaluation: run ONCE (Saturday evening), after choosing the experiment(s) on validation.
# usage (inside tmux on hack04, from ~/psi_work):  bash scripts/final_test.sh <experiment> [<experiment> ...]
# Scores stock Cellpose and each named experiment on the test samples (5,7,8,11) at 3x and 6x, then the
# two-pass merge using the area threshold that was best ON VALIDATION (nothing is tuned on test).
# Results: runs_test/<tag>_summary.json (single pass) and runs_test/merge_<tag>.json (two-pass).
set -eu
cd ~/psi_work
py() { nice -n 5 ~/venvs/psi/bin/python -I "$@"; }
TEST=$(py -c "import json; print(','.join(map(str, json.load(open('splits.json'))['test'])))")
best_thr() {  # best two-pass area threshold on validation in a merge json (fine 3x + coarse 6x)
  py -c "import json, sys; ms = [m for m in json.load(open(sys.argv[1]))['pooled'] if m['mode'] == 'merge' and m['fine'] == 3 and m['coarse'] == 6]; print(max(ms, key=lambda m: m['all_AP50'])['area_thr'])" "$1"
}
echo "=== $(date +%F_%T) stock Cellpose on test $TEST"
[ -f runs_test/stock_summary.json ] || py scripts/eval_test.py --tag stock --channels polyt --factors 3,6
py scripts/merge_passes.py --preds runs_test/preds --tag stock --samples "$TEST" --channels polyt --fine 3 --coarse 6 \
   --area-thr "$(best_thr baseline/merge_val_polyt.json)" --out runs_test/merge_stock.json | tail -3
for exp in "$@"; do
  ch=$(py -c "import json, sys; print(json.load(open(sys.argv[1]))['channels'])" "runs/$exp/summary.json")
  echo "=== $(date +%F_%T) $exp ($ch) on test $TEST"
  py scripts/eval_test.py --tag "$exp" --model "runs/$exp/models/$exp" --channels "$ch" --factors 3,6
  py scripts/merge_passes.py --preds runs_test/preds --tag "$exp" --samples "$TEST" --channels "$ch" --fine 3 --coarse 6 \
     --area-thr "$(best_thr "runs/$exp/merge_val.json")" --out "runs_test/merge_$exp.json" | tail -3
done
echo "=== $(date +%F_%T) done: runs_test/*_summary.json and runs_test/merge_*.json"
