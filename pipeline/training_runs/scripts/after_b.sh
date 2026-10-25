#!/usr/bin/env bash
# wait for training session $1 to end, then save TTA flows (plain + CLAHE) at 2,3,4,6 for model $2
S=$1; M=$2
while tmux has-session -t $S 2>/dev/null; do sleep 20; done
[ -f runs/$M/models/$M ] || { echo "MISSING runs/$M/models/$M" >> logs/after_$S.log; exit 1; }
PY=/ephemeral/miniforge/envs/plant311/bin/python
$PY -I scripts/infer_sweep.py flows --model $M=runs/$M/models/$M --samples 1,2 --factors 2,3,4,6 --augment 1 2>&1 | grep -v -i warn >> logs/after_$S.log
$PY -I scripts/infer_sweep.py flows --model $M=runs/$M/models/$M --samples 1,2 --factors 2,3,4,6 --augment 1 --pre clahe --suffix __clahe 2>&1 | grep -v -i warn >> logs/after_$S.log
echo FLOWS_DONE >> logs/after_$S.log
