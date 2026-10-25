#!/bin/bash
# Inference engineering (user, 2026-10-25 01:40): Adit's multiscale + TTA + CLAHE pipeline on our existing cpsam
# checkpoints, no training, weights read-only. Checkpoints chosen by rules fixed before any run:
#   e100: the real-only 100 ep seed with the best team two-pass AP@0.5 on VAL 1,2,6,10 (our final-model rule)
#   e200: the real-only 200 ep seed with the best ds2+ds3 AP@0.5 on VAL 1+2 (team protocol)
# One GPU job per (checkpoint, VAL sample). Results compared with other teams' models on VAL 1+2 ONLY
# (Adit's model trained on callus 6 and 10).
CAPS=${CAPS:-"l40s:4 h200:2 a10:2 rtx_6000_pro:2"}
source "$(dirname "$0")/sprint_lib.sh"
export PSI_CALLUS_ROOT=$P/data/hackathon-data/callus PSI_EVAL_CACHE=$V/cache_evalkit
pick() {   # family group mode
  $PYL - "$@" <<'PY'
import json, sys
fam, group, mode = sys.argv[1:]
best = max(range(3), key=lambda s: json.load(open(f"runs_team/{fam}_s{s}/summary.json"))[group][mode]["all_AP50"])
print(f"{fam}_s{best}")
PY
}
E100=$(pick fr_real_e100 val_1_2_6_10 two_pass_3_6)
E200=$(pick fr_real_e200 team_val_1_2 ms_2_3)
log "checkpoints: $E100 (best two-pass on VAL 1,2,6,10), $E200 (best ds2+ds3 on VAL 1+2)"
for n in 1 2 6 10; do
  for t in $E100 $E200; do
    [ -s runs_ms/$t/rows_callus_$n.jsonl ] && { log "$t callus_$n done already"; continue; }
    m=$($PYL -c "import json; print(json.load(open('models/${t}_trainlog.json'))['model_path'])")
    throttle; g=$(pick_gpu)
    ( log "ms $t callus_$n on $g"; gpuj $g sp-ms-$t-c$n python infer_ms.py --model "$m" --tag $t --samples $n --out runs_ms
      [ -s runs_ms/$t/rows_callus_$n.jsonl ] && log "ms scored $t callus_$n" || log "FAIL ms $t callus_$n" ) &
    sleep 2
  done
done
wait
log "ms done"
