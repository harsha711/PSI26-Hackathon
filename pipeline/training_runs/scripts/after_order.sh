#!/usr/bin/env bash
# flows (plain + CLAHE, TTA, 2/3/4/6x) for model $2 once $1 "END exit" lines are in logs/q_order.log, then score with the adit_v2 pipeline
K=$1; M=$2; cd ~/psi_work
until [ "$(grep -c "END exit" logs/q_order.log 2>/dev/null)" -ge "$K" ]; do sleep 20; done
[ -f runs/$M/models/$M ] || { echo "MISSING $M"; exit 1; }
PY=/ephemeral/miniforge/envs/plant311/bin/python
$PY -I scripts/infer_sweep.py flows --model $M=runs/$M/models/$M --samples 1,2 --factors 2,3,4,6 --augment 1 2>&1 | grep "\[flows\]"
$PY -I scripts/infer_sweep.py flows --model $M=runs/$M/models/$M --samples 1,2 --factors 2,3,4,6 --augment 1 --pre clahe --suffix __clahe 2>&1 | grep "\[flows\]"
~/venvs/psi/bin/python -I scripts/final_select.py --set ${M}_v2=$M,${M}__clahe --augment 1 --cpt 0.0 --ft 0.4 --min2 4000 --scale4 2>&1 | grep "\[final\]" | tee -a logs/final_select.log
echo ORDER_SCORED $M
