#!/bin/bash
# Leaf experiment driver (user approved 2026-10-25 03:30: "go ahead with all the combos"). Design in EXPERIMENT_LOG
# "LEAF EXPERIMENT". Waits for runs_leaf/stats.json (leaf_stats.py), writes the per-fold split files, makes leaf crops
# (training leaf only is used for training), then runs: L0 existing checkpoints on both leaves; L1 callus + leaf_k
# (50/50), L2 callus + IM + SAM + leaf_k (25% each), L3 callus + IM + SAM (33% each); seeds 0, 1, 2.
CAPS=${CAPS:-"l40s:6 h200:2 rtx_6000_pro:5 a10:2"}
source "$(dirname "$0")/sprint_lib.sh"
D=$P/data/hackathon-data
until [ -s runs_leaf/stats.json ]; do sleep 30; done
log "stats ready"
$PYL - <<'PY'
import json, os
s = json.load(open("split.json"))
for k in (1, 2):
    d = f"splits_leaf/fold_{k}"
    os.makedirs(d, exist_ok=True)
    f = {**s, "test_organs": [], "train": s["train"] + [f"leaf_{k}"], "test": s["test"] + [f"leaf_{3 - k}"]}
    if not os.path.exists(f"{d}/split.json"):
        json.dump(f, open(f"{d}/split.json", "w"), indent=1)
        print(f"wrote {d}/split.json: train + leaf_{k}, test + leaf_{3 - k}")
PY
fk() { $PYL -c "
import json; s = json.load(open('runs_leaf/stats.json')); ok = (1, 2, 3, 4, 5, 6, 8, 10, 12)
print(min(ok, key=lambda f: abs(f - s['leaf_$1']['factor_match_callus_3x'])))"; }
larm() {   # name leaves train-args...
  local n=$1 lv=$2 g; shift 2
  [ -s runs_leaf/scores/$n/summary.json ] && { log "$n: done already"; return; }
  squeue -u $USER -h -o %j | grep -qx "sp-$n" && { log "$n: running already"; return; }
  throttle; g=$(pick_gpu)
  ( log "start $n on $g"; gpuj $g sp-$n bash leaf_arm_job.sh $n $lv "$@"
    if [ ! -s runs_leaf/scores/$n/summary.json ]; then g=$(pick_gpu); log "retry $n on $g"; gpuj $g sp-$n bash leaf_arm_job.sh $n $lv "$@"; fi
    [ -s runs_leaf/scores/$n/summary.json ] && log "scored $n" || log "FAIL $n (runs/ncpsi_v2/sprint/sp-${n}_*)" ) &
  sleep 2
}
# L0: no training
for t in stock_cpsam_v2 fr_real_e100_s0 fr_real_e100_s1 fr_real_e100_s2 tx_imsam25_s0 tx_imsam25_s1 tx_imsam25_s2; do
  larm $t 1,2
done
# leaf crops per fold (training leaf at its matched factor, 1024 px crops like callus at 3x)
for k in 1 2; do
  f=$(fk $k); out=crops_leaf/fold_$k
  if [ ! -s $out/manifest.csv ]; then
    cpu crop-leaf$k "$PYL -u make_crops.py --root $D --split splits_leaf/fold_$k/split.json --out $out --organs leaf \
      --stains dapi,polyt --size $((1024 * f)) --downsample $f --min-coverage 0.2 --max-per-sample 24" &
  fi
done
wait_crops() { until [ -s crops_leaf/fold_$1/manifest.csv ]; do sleep 30; done; }
wait_crops 1; wait_crops 2
for k in 1 2; do
  echo "leaf_$k at factor $(fk $k) (median cell matched to callus at 3x); native crop $((1024 * $(fk $k))) px; min coverage 0.2" \
    > crops_leaf/fold_$k/harmonisation.txt
  log "fold $k: $(ls crops_leaf/fold_$k/train | grep -c _img.tif) leaf_$k crops at factor $(fk $k)"
done
cpu sheets-leaf "$PYL synth_sheets.py --compare callus=crops_callus_ds3/train leaf_1=crops_leaf/fold_1/train \
  leaf_2=crops_leaf/fold_2/train im=crops_tissue/im/train sam=crops_tissue/sam/train --out figs/sprint/leaf --n 4" &
C=crops_callus_ds3/train; IM=crops_tissue/im/train; SAM=crops_tissue/sam/train
for s in 0 1 2; do
  for k in 1 2; do
    larm lf_cl_leaf${k}_s$s $((3 - k)) --train $C --aux crops_leaf/fold_$k/train --aux-share 0.5 --seed $s \
      --split splits_leaf/fold_$k/split.json
    larm lf_all_leaf${k}_s$s $((3 - k)) --train $C --aux $IM $SAM crops_leaf/fold_$k/train --aux-share 0.75 --seed $s \
      --split splits_leaf/fold_$k/split.json
  done
  larm lf_imsam_eq_s$s 1,2 --train $C --aux $IM $SAM --aux-share 0.6667 --seed $s
done
wait
log "leaf experiment done"
