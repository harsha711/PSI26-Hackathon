#!/bin/bash
# Split v2 end to end, in the kit's order: freeze -> crops (CPU) -> baseline sweep on VAL ->
# real-only training -> evaluate -> compare. GPU steps run inside the held job (runs/hold/CURRENT).
#   tmux new -d -s psi-v2 "bash pipeline_v2.sh 2>&1 | tee .../runs/ncpsi_v2/pipeline.log"
# Never touches TEST: no step passes --final.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
D=$P/data/hackathon-data
cd $V
export TMPDIR=$P/tmp
log() { echo "$(date '+%F %T') $*"; }
H=$(cat $P/runs/hold/CURRENT)
[ "$(squeue -h -j "$H" -o %T)" = RUNNING ] || { log "hold $H is not running"; exit 1; }
gpu() { srun --jobid="$H" --overlap bash $P/jobs/in_hold.sh "$@"; }

[ -e split.json ] || cp split_v2.json split.json

log "crops: callus dapi+polyt, 3072 px native, downsample 3 and 2 (CPU jobs)"
for f in 3 2; do
  sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=psi-crops-v2-ds$f -c 2 --mem=24G \
    --time=02:00:00 --output=$P/runs/ncpsi_v2/crops_ds${f}_%j.out \
    --wrap="$P/envs/psi/bin/python -u make_crops.py --root $D --split split.json --organs callus \
            --stains dapi,polyt --size 3072 --downsample $f --out crops_callus_ds$f" &
done
wait
for f in 3 2; do
  C=crops_callus_ds$f
  log "$C: $(ls $C/train/*_img.tif | wc -l) train, $(ls $C/val/*_img.tif | wc -l) val, $(ls $C/test/*_img.tif | wc -l) test"
done

log "baseline sweep on VAL (stock cpsam + cpsam_v2; DAPI, PolyT, both; plus two-pass at ds3)"
for f in 3 2; do
  C=crops_callus_ds$f
  for M in cpsam cpsam_v2; do
    for ch in 0 1 0,1; do
      gpu python run_cellpose.py --crops $C/val --out preds/$C --model $M --channels $ch --diameter 0 \
        || log "FAIL $C $M ch$ch"
    done
  done
done
# second pass at half the ds3 resolution (= the team's 6x), merged with the native ds3 pass
for M in cpsam cpsam_v2; do
  for ch in 1 0,1; do
    gpu python run_cellpose.py --crops crops_callus_ds3/val --out preds/crops_callus_ds3 --model $M \
      --channels $ch --diameter 0 --two-pass 60 --max-size-fraction 0.9 || log "FAIL two-pass $M ch$ch"
  done
done
for f in 3 2; do
  C=crops_callus_ds$f
  for d in preds/$C/*/; do
    gpu python evaluate.py --gt $C/val --pred "$d" --note "baseline $C" > /dev/null || log "FAIL eval $d"
  done
done

log "real-only training on train crops (callus 9,3,4 at ds3): 100 epochs x 100 patches"
for spec in "real_only_both:0,1" "real_only_polyt:1"; do
  N=${spec%%:*}_ds3; ch=${spec##*:}
  gpu python train.py --train crops_callus_ds3/train --val crops_callus_ds3/val --channels $ch \
    --epochs 100 --nimg-per-epoch 100 --name $N --save-dir models || { log "FAIL train $N"; continue; }
  CK=$($P/envs/psi/bin/python -c "import json; print(json.load(open('models/${N}_trainlog.json'))['model_path'])")
  gpu python run_cellpose.py --crops crops_callus_ds3/val --out preds/crops_callus_ds3 --model "$CK" \
    --channels $ch --diameter 0 --name $N || log "FAIL predict $N"
  gpu python evaluate.py --gt crops_callus_ds3/val --pred preds/crops_callus_ds3/$N --note "trained ds3" > /dev/null \
    || log "FAIL eval $N"
done

log "results (VAL, pooled over crops)"
$P/envs/psi/bin/python - <<'PY'
import pandas as pd
d = pd.read_csv("results.csv")
d = d[d["split"] == "val"].drop_duplicates("run", keep="last")
cols = ["run", "note", "AP@0.5", "AP@0.75", "AP@0.5_sample_mean", "recall@0.5_small", "recall@0.5_medium",
        "recall@0.5_large", "n_merges", "n_splits"]
print(d[[c for c in cols if c in d]].sort_values("AP@0.5", ascending=False).round(3).to_string(index=False))
base = d[d["note"] == "baseline crops_callus_ds3"].sort_values("AP@0.5").iloc[-1]["run"]
open("best_baseline_ds3.txt", "w").write(base)
PY
B=$(cat best_baseline_ds3.txt)
for N in real_only_both_ds3 real_only_polyt_ds3; do
  [ -d preds/crops_callus_ds3/$N ] || continue
  log "compare.py: $B (best stock at ds3) vs $N"
  $P/envs/psi/bin/python compare.py preds/crops_callus_ds3/$B preds/crops_callus_ds3/$N
done
log "pipeline v2 done"
