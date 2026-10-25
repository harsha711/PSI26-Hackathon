#!/usr/bin/env bash
# Use other organs to improve callus (VM T4), quick mode (plain, no TTA) first. Nothing pushed.
#  1. ensemble adit_v3 + vm_multi_real (trained after the multi-organ warm-up)
#  2. mixed fine-tune of adit_v3: 70% real callus + 30% synthetic (300) and real other-organ crops (308), 30 epochs
#  3. quick scores of the mixed model, alone and with adit_v3
cd ~/psi_work
PY="nice -n 5 $HOME/venvs/dino/bin/python -I"
Q="--augment 0 --cpt 0.0 --ft 0.4 --min2 4000 --scale4"
echo "=== $(date +%F_%T) START ensemble flows"
$PY scripts/infer_sweep.py flows --model vm_multi_real=runs/vm_multi_real/models/vm_multi_real --samples 1,2 --factors 2,3,4,6 --augment 0 2>&1 | grep -E "\[flows\]|rror"
$PY scripts/final_select.py --set adit_v3_q=adit_v3 --set ens_v3_organs_q=adit_v3,vm_multi_real --set organs_alone_q=vm_multi_real $Q 2>&1 | grep -E "\[final\]|rror"
echo "=== $(date +%F_%T) ENSEMBLE DONE"
echo "=== $(date +%F_%T) START mix"
$PY scripts/train_arms_v3.py --name vm_v3_mix --init-model /tmp/psi26_models/final_candidates/adit_v3/model.pt \
    --real-dev 9,3,4,6,10 --synth data/syn3x:300 --synth data/organs --real-frac 0.7 --channels polyt --factor 3 \
    --epochs 30 --nimg-per-epoch 100 --val 1,2 --eval-factors 3
echo "=== $(date +%F_%T) END mix exit=$?"
[ -f runs/vm_v3_mix/models/vm_v3_mix ] || { echo "no mix model"; exit 1; }
$PY scripts/infer_sweep.py flows --model vm_v3_mix=runs/vm_v3_mix/models/vm_v3_mix --samples 1,2 --factors 2,3,4,6 --augment 0 2>&1 | grep -E "\[flows\]|rror"
$PY scripts/final_select.py --set mix_alone_q=vm_v3_mix --set ens_v3_mix_q=adit_v3,vm_v3_mix $Q 2>&1 | grep -E "\[final\]|rror"
echo "=== $(date +%F_%T) MIX SCORED"
