#!/bin/bash
# Pilot: is synthetic data helping at all? Run inside tmux on the login node (split v2, VAL only).
#   1. 3-pass check on VAL (inference only): does a ~13x pass lift large-cell recall?
#   2. render 150 plant-aware + 150 naive images from the same TRAIN masks (CPU job)
#   3. three fine-tunes with the SAME step budget (100 epochs x 100 patches, batch 1), run together
#      on the held GPU: real-only, real + plant-aware (50/50), real + naive (50/50)
#   4. predict VAL, evaluate, compare.py
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
cd $V
export TMPDIR=$P/tmp
log() { echo "$(date '+%F %T') $*"; }
H=$(cat $P/runs/hold/CURRENT)
[ "$(squeue -h -j "$H" -o %T)" = RUNNING ] || { log "hold $H is not running"; exit 1; }
gpu() { srun --jobid="$H" --overlap bash $P/jobs/in_hold.sh "$@"; }
C=crops_callus_ds3
PR=preds/$C
ck() { $P/envs/psi/bin/python -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }

log "rendering pilot sets (CPU, 8 workers)"
for kind in plant naive; do
  flag=$([ $kind = naive ] && echo --naive)
  sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=psi-render-$kind -c 8 --mem=32G \
    --time=01:00:00 --output=$P/runs/ncpsi_v2/render_${kind}_%j.out \
    --wrap="$P/envs/psi/bin/python -u render.py --masks $C/train --calibrate $C/train --n 150 --workers 8 \
            --seed 7 $flag --out synth/pilot_${kind}_ds3" &
done

log "3-pass check on VAL (native + 2x + ~4.3x coarser = ~13x total from native)"
for spec in "cpsam_v2:0,1:cpsam_v2" "real_only_both_ds3:0,1:" "real_only_polyt_ds3:1:"; do
  IFS=: read -r name ch model <<< "$spec"
  M=${model:-$(ck $name)}
  for passes in "60" "60 130"; do
    tag=$([ "$passes" = 60 ] && echo 2p || echo 3p)
    gpu python run_cellpose.py --crops $C/val --out $PR --model "$M" --channels $ch --diameter 0 \
      --two-pass $passes --max-size-fraction 0.9 --name ${name}_${tag} || log "FAIL $name $tag"
    gpu python evaluate.py --gt $C/val --pred $PR/${name}_${tag} --note "multipass ds3" > /dev/null || log "FAIL eval"
  done
done
wait
ls synth/pilot_plant_ds3/*_img.tif synth/pilot_naive_ds3/*_img.tif > /dev/null || { log "render FAILED"; exit 1; }
log "rendered: $(ls synth/pilot_plant_ds3/*_img.tif | wc -l) plant-aware, $(ls synth/pilot_naive_ds3/*_img.tif | wc -l) naive"

log "fine-tunes (same budget: 100 epochs x 100 patches), run concurrently on GPU $H"
T="--val $C/val --channels 0,1 --epochs 100 --nimg-per-epoch 100 --save-dir models"
gpu python train.py --train $C/train --name pilot_real_only $T > $P/runs/ncpsi_v2/train_pilot_real_only.log 2>&1 &
gpu python train.py --train $C/train synth/pilot_plant_ds3 --synth-share 0.5 --name pilot_plant50 $T \
  > $P/runs/ncpsi_v2/train_pilot_plant50.log 2>&1 &
gpu python train.py --train $C/train synth/pilot_naive_ds3 --synth-share 0.5 --name pilot_naive50 $T \
  > $P/runs/ncpsi_v2/train_pilot_naive50.log 2>&1 &
wait
for N in pilot_real_only pilot_plant50 pilot_naive50; do
  grep -E "patch share|saved|Error|error" $P/runs/ncpsi_v2/train_$N.log | tail -3
  gpu python run_cellpose.py --crops $C/val --out $PR --model "$(ck $N)" --channels 0,1 --diameter 0 --name $N \
    || { log "FAIL predict $N"; continue; }
  gpu python evaluate.py --gt $C/val --pred $PR/$N --note "pilot" > /dev/null || log "FAIL eval $N"
done

log "results (VAL)"
$P/envs/psi/bin/python - <<'PY'
import pandas as pd
d = pd.read_csv("results.csv")
d = d[(d["split"] == "val") & d["gt_dir"].str.contains("ds3")].drop_duplicates("run", keep="last")
d = d[d["note"].isin(["pilot", "multipass ds3", "trained ds3"])]
cols = ["run", "note", "AP@0.5", "AP@0.75", "AP@0.5_sample_mean", "recall@0.5_small", "recall@0.5_medium",
        "recall@0.5_large", "n_merges", "n_splits"]
print(d[cols].sort_values("AP@0.5", ascending=False).round(3).to_string(index=False))
PY
for pair in "pilot_real_only pilot_plant50" "pilot_real_only pilot_naive50" "pilot_naive50 pilot_plant50"; do
  set -- $pair
  log "compare.py: $1 vs $2"
  $P/envs/psi/bin/python compare.py $PR/$1 $PR/$2
done
log "pilot done"
