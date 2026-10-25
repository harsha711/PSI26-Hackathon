#!/bin/bash
# Mesh-slice synthetic data, biased to small dense cells, at the ds3 training scale; then the same
# 3-way comparison as the pilot (10,000 steps each). VAL only. Run in tmux on the login node.
# Meshes: im meristem tips + sam first, then root. callus.ply held back (specimen unknown: if it is
# one of the val/test samples its slices would copy held-out cells). leaf never (test organ).
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
D=$P/data/hackathon-data
cd $V
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl
PY=$P/envs/psi/bin/python
log() { echo "$(date '+%F %T') $*"; }
H=$(cat $P/runs/hold/CURRENT)
[ "$(squeue -h -j "$H" -o %T)" = RUNNING ] || { log "hold $H is not running"; exit 1; }
gpu() { srun --jobid="$H" --overlap bash $P/jobs/in_hold.sh "$@"; }
cpu() { local name=$1; shift; sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=$name \
          -c 8 --mem=48G --time=01:30:00 --output=$P/runs/ncpsi_v2/${name}_%j.out --wrap="$*"; }
IM=$(ls $D/im/3d/im_tip_*.ply | tr '\n' ' ')
SAM="$D/sam/3d/sam_1.ply $D/sam/3d/sam_2.ply"
ROOT=$D/root/3d/root.ply
NAMES=$(for m in $IM $SAM $ROOT; do basename $m; done | tr '\n' ' ')

log "slicing at the ds3 scale (targets = 10th-50th pct of whole real TRAIN cells)"
rm -rf slices/mesh_ds3 synth/mesh_plant_ds3 synth/mesh_naive_ds3
cpu psi-slice "$PY -u mesh_slice.py --meshes $IM --scale-from crops_callus_ds3/train --n-per-mesh 12 --workers 8 --seed 1 --out slices/mesh_ds3/im \
  && $PY -u mesh_slice.py --meshes $SAM $ROOT --scale-from crops_callus_ds3/train --n-per-mesh 30 --workers 3 --seed 2 --out slices/mesh_ds3/other" \
  || { log "slicing FAILED"; exit 1; }
mkdir -p slices/mesh_ds3/all
( cd slices/mesh_ds3/all && for f in ../im/*_img_masks.tif ../other/*_img_masks.tif; do ln -sf $f .; done )
log "slices: $(ls slices/mesh_ds3/all/*_img_masks.tif | wc -l)"

log "rendering 300 plant-aware + 300 naive from the same slices (same seed = same mask per image)"
cpu psi-render-mesh "$PY -u render.py --masks slices/mesh_ds3/all --calibrate crops_callus_ds3/train --mesh-sources $NAMES --n 300 --workers 8 --seed 11 --out synth/mesh_plant_ds3 \
  && $PY -u render.py --masks slices/mesh_ds3/all --calibrate crops_callus_ds3/train --mesh-sources $NAMES --n 300 --workers 8 --seed 11 --naive --out synth/mesh_naive_ds3 \
  && $PY plot_synth.py synth/mesh_plant_ds3 figs/mesh_plant_preview.png --n 6 && $PY plot_synth.py synth/mesh_naive_ds3 figs/mesh_naive_preview.png --n 6" \
  || { log "render FAILED"; exit 1; }
log "rendered: $(ls synth/mesh_plant_ds3/*_img.tif | wc -l) plant-aware, $(ls synth/mesh_naive_ds3/*_img.tif | wc -l) naive"

log "fine-tunes (same budget: 100 epochs x 100 patches), concurrently on GPU $H"
T="--val crops_callus_ds3/val --channels 0,1 --epochs 100 --nimg-per-epoch 100 --save-dir models"
gpu python train.py --train crops_callus_ds3/train --name mesh_real_only $T > $P/runs/ncpsi_v2/train_mesh_real_only.log 2>&1 &
gpu python train.py --train crops_callus_ds3/train synth/mesh_plant_ds3 --synth-share 0.5 --name mesh_plant50 $T \
  > $P/runs/ncpsi_v2/train_mesh_plant50.log 2>&1 &
gpu python train.py --train crops_callus_ds3/train synth/mesh_naive_ds3 --synth-share 0.5 --name mesh_naive50 $T \
  > $P/runs/ncpsi_v2/train_mesh_naive50.log 2>&1 &
wait
for N in mesh_real_only mesh_plant50 mesh_naive50; do
  grep -E "patch share|saved|Error|Leakage" $P/runs/ncpsi_v2/train_$N.log | tail -3
  M=$($PY -c "import json; print(json.load(open('models/${N}_trainlog.json'))['model_path'])") || { log "FAIL train $N"; continue; }
  gpu python run_cellpose.py --crops crops_callus_ds3/val --out preds/crops_callus_ds3 --model "$M" --channels 0,1 --diameter 0 --name $N \
    || { log "FAIL predict $N"; continue; }
  gpu python evaluate.py --gt crops_callus_ds3/val --pred preds/crops_callus_ds3/$N --note "mesh" > /dev/null || log "FAIL eval $N"
done

log "results (VAL)"
$PY - <<'PY'
import pandas as pd
d = pd.read_csv("results.csv")
d = d[(d["split"] == "val") & d["gt_dir"].str.contains("ds3")].drop_duplicates("run", keep="last")
d = d[d["note"].isin(["mesh", "pilot"])]
cols = ["run", "note", "AP@0.5", "AP@0.75", "AP@0.5_sample_mean", "recall@0.5_small", "recall@0.5_medium",
        "recall@0.5_large", "AP@0.5_small", "n_merges", "n_splits"]
print(d[cols].sort_values("AP@0.5", ascending=False).round(3).to_string(index=False))
PY
for pair in "pilot_real_only mesh_real_only" "mesh_real_only mesh_plant50" "mesh_real_only mesh_naive50" "mesh_naive50 mesh_plant50"; do
  set -- $pair
  log "compare.py: $1 vs $2"
  $PY compare.py preds/crops_callus_ds3/$1 preds/crops_callus_ds3/$2
done
log "mesh done"
