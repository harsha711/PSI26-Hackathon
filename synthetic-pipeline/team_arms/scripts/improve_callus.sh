#!/usr/bin/env bash
# Improve a given Cellpose model on callus validation (1, 2) with real callus + synthetic + other organs' real crops.
# Runs on the team VM (T4). Nothing is pushed anywhere.
#
#   usage (from ~/psi_work):  scripts/improve_callus.sh /path/to/model.pt NAME [EPOCHS]
#
#   1. quick baseline   : NAME's predictions (plain image, no TTA, scales 2/3/4/6) -> adit_v2 merge -> AP@0.5
#   2. mixed fine-tune  : from NAME, 30 epochs (default), 70% real callus 9,3,4,6,10 + 30% synthetic (300 GAN-refined
#                         pairs) and real crops of leaf, im, sam, nodule, root (308) -> NAME_mix
#   3. quick scores     : NAME_mix alone, and NAME + NAME_mix averaged
#   4. full check       : only if something beats the quick baseline on BOTH samples: TTA, plain + CLAHE, same merge
# Log: logs/improve_NAME.log
set -u
M=$1; N=$2; E=${3:-30}
cd ~/psi_work
[ -f "$M" ] || { echo "model not found: $M"; exit 1; }
PY="nice -n 5 $HOME/venvs/dino/bin/python -I"
Q="--augment 0 --cpt 0.0 --ft 0.4 --min2 4000 --scale4"
flows() {  # name path augment [pre]
  if [ -n "${4:-}" ]; then extra="--pre $4 --suffix __$4"; else extra=""; fi
  $PY scripts/infer_sweep.py flows --model "$1=$2" --samples 1,2 --factors 2,3,4,6 --augment $3 $extra 2>&1 | grep -E "\[flows\]|rror"
}
echo "=== $(date +%F_%T) START $N ($M)"
flows "$N" "$M" 0
$PY scripts/final_select.py --set ${N}_q=$N $Q 2>&1 | grep -E "\[final\]|rror"
echo "=== $(date +%F_%T) BASELINE DONE"

$PY scripts/train_arms_v3.py --name ${N}_mix --init-model "$M" --real-dev 9,3,4,6,10 \
    --synth data/syn3x:300 --synth data/organs --real-frac 0.7 --channels polyt --factor 3 \
    --epochs $E --nimg-per-epoch 100 --val 1,2 --eval-factors 3
echo "=== $(date +%F_%T) END mix exit=$?"
MM=runs/${N}_mix/models/${N}_mix
[ -f $MM ] || { echo "no mix model"; exit 1; }
flows ${N}_mix $MM 0
$PY scripts/final_select.py --set ${N}_mix_q=${N}_mix --set ${N}_ens_q=$N,${N}_mix $Q 2>&1 | grep -E "\[final\]|rror"
echo "=== $(date +%F_%T) QUICK DONE"

win=$($HOME/venvs/dino/bin/python -I - "$N" <<'PY'
import json, sys
n = sys.argv[1]
rows = {r['set']: r for r in map(json.loads, open('runs_infer/final_select.jsonl'))
        if r.get('augment') == 0 and r.get('scale4') and r['set'] in (f'{n}_q', f'{n}_mix_q', f'{n}_ens_q')}
b = rows.get(f'{n}_q')
good = [r for k, r in rows.items() if b and k != f'{n}_q' and r['all_AP50'] > b['all_AP50']
        and all(x > y for x, y in zip(r['per_sample'], b['per_sample']))]
print(max(good, key=lambda r: r['all_AP50'])['set'] if good else '')
PY
)
if [ -z "$win" ]; then echo "=== $(date +%F_%T) nothing beats $N on both samples; done"; exit 0; fi
echo "=== $(date +%F_%T) WINNER (quick): $win -> full check (TTA, plain + CLAHE)"
for nm in $N ${N}_mix; do
  p=$M; [ $nm = ${N}_mix ] && p=$MM
  flows $nm $p 1; flows $nm $p 1 clahe
done
$PY scripts/final_select.py --set ${N}_full=$N,${N}__clahe --set ${N}_mix_full=${N}_mix,${N}_mix__clahe \
    --set ${N}_ens_full=$N,${N}__clahe,${N}_mix,${N}_mix__clahe \
    --augment 1 --cpt 0.0 --ft 0.4 --min2 4000 --scale4 2>&1 | grep -E "\[final\]|rror"
echo "=== $(date +%F_%T) FULL DONE"
