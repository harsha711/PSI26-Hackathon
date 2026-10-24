#!/usr/bin/env bash
# Final TEST evaluation, v2 (Sat Oct 24). Run ONCE, after the frozen choice is recorded in NOTES.md (Decisions, "Final test
# plan", 11:31 am). Same protocol as final_test.sh (eval_test.py at 3x and 6x, then merge_passes.py with each model's best
# validation threshold), with two changes:
#   - stock is scored with PolyT+DAPI, our best stock on validation (two-pass 0.179). Stock PolyT on test was already scored
#     by Adit's branch with identical weights and protocol, and Harsha decided to reuse that result instead of rescoring it.
#   - every input is checked before any test image is read, and a model already scored on test is skipped (scored once).
# usage (inside tmux on hack04, from ~/psi_work):  bash scripts/final_test_v2.sh <experiment> [<experiment> ...]
#        CHECK_ONLY=1 bash scripts/final_test_v2.sh ...   checks inputs and prints the frozen thresholds; reads no test data
# Each experiment needs runs/<exp>/summary.json (gives its channels), runs/<exp>/models/<exp> and runs/<exp>/merge_val.json.
set -eu
cd ~/psi_work
py() { nice -n 5 ~/venvs/psi/bin/python -I "$@"; }
TEST=$(py -c "import json; print(','.join(map(str, json.load(open('splits.json'))['test'])))")
best_thr() {  # best two-pass area threshold on validation in a merge json (fine 3x + coarse 6x)
  py -c "import json, sys; ms = [m for m in json.load(open(sys.argv[1]))['pooled'] if m['mode'] == 'merge' and m['fine'] == 3 and m['coarse'] == 6]; print(max(ms, key=lambda m: m['all_AP50'])['area_thr'])" "$1"
}
channels() { py -c "import json, sys; print(json.load(open(sys.argv[1]))['channels'])" "$1"; }
echo "=== $(date +%F_%T) final test v2 on samples $TEST; scoring code md5:"
md5sum scripts/eval_test.py scripts/merge_passes.py scripts/evalkit.py scripts/final_test_v2.sh
echo "stock_both: channels polyt+dapi, frozen two-pass threshold $(best_thr baseline/merge_val_polyt+dapi.json)"
for exp in "$@"; do
  for f in "runs/$exp/summary.json" "runs/$exp/models/$exp" "runs/$exp/merge_val.json"; do
    [ -s "$f" ] || { echo "MISSING $f; nothing scored"; exit 1; }
  done
  echo "$exp: channels $(channels "runs/$exp/summary.json"), frozen two-pass threshold $(best_thr "runs/$exp/merge_val.json"), model md5 $(md5sum < "runs/$exp/models/$exp" | cut -c1-32)"
done
[ "${CHECK_ONLY:-0}" = 1 ] && { echo "CHECK_ONLY: inputs complete; no test data read"; exit 0; }
mkdir -p runs_test
echo "=== $(date +%F_%T) stock Cellpose PolyT+DAPI on test $TEST"
[ -f runs_test/stock_both_summary.json ] || py scripts/eval_test.py --tag stock_both --channels polyt+dapi --factors 3,6
py scripts/merge_passes.py --preds runs_test/preds --tag stock_both --samples "$TEST" --channels polyt+dapi --fine 3 --coarse 6 \
   --area-thr "$(best_thr baseline/merge_val_polyt+dapi.json)" --out runs_test/merge_stock_both.json | tail -3
for exp in "$@"; do
  ch=$(channels "runs/$exp/summary.json")
  echo "=== $(date +%F_%T) $exp ($ch) on test $TEST"
  if [ -f "runs_test/${exp}_summary.json" ]; then
    echo "$exp was already scored on test; not rescoring"
  else
    py scripts/eval_test.py --tag "$exp" --model "runs/$exp/models/$exp" --channels "$ch" --factors 3,6
  fi
  py scripts/merge_passes.py --preds runs_test/preds --tag "$exp" --samples "$TEST" --channels "$ch" --fine 3 --coarse 6 \
     --area-thr "$(best_thr "runs/$exp/merge_val.json")" --out "runs_test/merge_$exp.json" | tail -3
done
echo "=== $(date +%F_%T) done: runs_test/*_summary.json and runs_test/merge_*.json"
