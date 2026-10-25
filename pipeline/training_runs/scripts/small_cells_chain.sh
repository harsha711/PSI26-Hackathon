#!/usr/bin/env bash
# (ran on the team VM as scripts/after_stage2.sh, after the organs two-stage run)
# FAST path after stage 2 (VM T4): quick adit_v3 flows (plain, no TTA) -> small-cell rules; only if a rule beats the
# baseline on BOTH samples: full adit_v3 flows (TTA, plain + CLAHE) -> rules again on the real pipeline. Nothing pushed.
cd ~/psi_work
PY="nice -n 5 $HOME/venvs/dino/bin/python -I"
A=adit_v3=/tmp/psi26_models/final_candidates/adit_v3/model.pt
until grep -q "END stage2" logs/vm_chain.log; do sleep 30; done
v=$(tr '\r' '\n' < logs/vm_chain.log | grep -E "^\[vm_multi_real\] VAL \[1, 2\] f=3" | grep -oE "AP50=[0-9.]+" | cut -d= -f2)
echo "=== $(date +%F_%T) stage2 vm_multi_real single-pass 3x AP50=${v:-none} (adit_v3: 0.441)"
$PY scripts/infer_sweep.py flows --model $A --samples 1,2 --factors 2,3,4,6 --augment 0 2>&1 | grep "\[flows\]"
echo "=== $(date +%F_%T) QUICK FLOWS DONE"
$PY scripts/small_cells.py --members adit_v3 --tag quick_plain_noTTA --aug 0 2>&1 | grep -E "^\[|rror" | tee -a logs/small_cells.log
echo "=== $(date +%F_%T) QUICK RULES DONE"
win=$($HOME/venvs/dino/bin/python -I - <<'PY'
import json
rows = [json.loads(l) for l in open('runs_infer/small_cells.jsonl') if '"quick_plain_noTTA"' in l]
b = next(r for r in rows if r['rule'] == 'base')
good = [r for r in rows if r['rule'] != 'base' and r['all_AP50'] > b['all_AP50']
        and all(x > y for x, y in zip(r['per_sample'], b['per_sample']))]
print(max(good, key=lambda r: r['all_AP50'])['rule'] if good else '')
PY
)
if [ -z "$win" ]; then echo "=== $(date +%F_%T) NO RULE beats the baseline on both samples: full run skipped"; exit 0; fi
echo "=== $(date +%F_%T) WINNER (quick): $win -> confirming on the full adit_v3 pipeline"
$PY scripts/infer_sweep.py flows --model $A --samples 1,2 --factors 2,3,4,6 --augment 1 2>&1 | grep "\[flows\]"
$PY scripts/infer_sweep.py flows --model $A --samples 1,2 --factors 2,3,4,6 --augment 1 --pre clahe --suffix __clahe 2>&1 | grep "\[flows\]"
echo "=== $(date +%F_%T) FULL FLOWS DONE"
$PY scripts/small_cells.py --members adit_v3,adit_v3__clahe --tag adit_v3_full 2>&1 | grep -E "^\[|rror" | tee -a logs/small_cells.log
echo "=== $(date +%F_%T) FULL RULES DONE"
