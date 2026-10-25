#!/usr/bin/env bash
# (ran on the team VM as scripts/run_1x.sh)
# 1x (full-resolution) quick pass for adit_v3 on validation, then the small-cell 1x rules. Nothing pushed.
cd ~/psi_work
PY="nice -n 5 $HOME/venvs/dino/bin/python -I"
echo "=== $(date +%F_%T) START 1x flows"
$PY scripts/flows_1x.py 2>&1 | grep -E "flows|rror"
echo "=== $(date +%F_%T) 1x FLOWS DONE"
$PY scripts/small_cells_1x.py 2>&1 | grep -E "^raw|^\[|rror"
echo "=== $(date +%F_%T) 1x RULES DONE"
