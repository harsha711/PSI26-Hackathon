#!/bin/bash
# Team protocol rescoring (2026-10-25 00:10): the sprint models were scored at 3x + 6x only; on VAL callus 1 + 2
# (the team's val) the best mode is our ds2 + ds3 merge, so score them there too (strict team evalkit, no training).
# Output tags <name>_t12 in runs_team/ (samples 1, 2; factors 2, 3 -> f2, f3, ms_2_3).
CAPS=${CAPS:-"a10:4 l40s:4 h200:2"}
source "$(dirname "$0")/sprint_lib.sh"
export PSI_CALLUS_ROOT=$P/data/hackathon-data/callus PSI_EVAL_CACHE=$V/cache_evalkit   # (first run lacked these)
score12() {   # name
  local n=$1 m g
  [ -s runs_team/${n}_t12/summary.json ] && { log "$n: t12 done already"; return; }
  m=$($PYL -c "import json; print(json.load(open('models/${n}_trainlog.json'))['model_path'])") || return
  throttle; g=$(pick_gpu)
  ( log "t12 $n on $g"; gpuj $g sp-t12-$n python team_eval.py --model "$m" --channels dapi+polyt --tag ${n}_t12 \
      --samples 1,2 --factors 2,3 --out runs_team; log "t12 $n: $(ls runs_team/${n}_t12/summary.json 2>/dev/null || echo FAIL)" ) &
  sleep 2
}
for s in 0 1 2; do for f in sp_cal10_c934 sp_cal25_c934 sp_tgt25b_c934; do
  n=${f}_s$s; [ $f = sp_tgt25b_c934 ] && [ $s = 2 ] && n=sp_tgt25_c934_s2
  score12 $n
done; done
wait
log "t12 done"
