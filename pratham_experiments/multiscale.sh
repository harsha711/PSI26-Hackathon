#!/bin/bash
# Small-cell gap: real-only model (pilot_real_only, trained at ds3) run on finer crops (ds2, ds1),
# merged with its ds3 prediction; plus a synthetic-only run in parallel. VAL only. Run in tmux.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
cd $V
export TMPDIR=$P/tmp
log() { echo "$(date '+%F %T') $*"; }
H=$(cat $P/runs/hold/CURRENT)
[ "$(squeue -h -j "$H" -o %T)" = RUNNING ] || { log "hold $H is not running"; exit 1; }
gpu() { srun --jobid="$H" --overlap bash $P/jobs/in_hold.sh "$@"; }
M=$($P/envs/psi/bin/python -c "import json; print(json.load(open('models/pilot_real_only_trainlog.json'))['model_path'])")
D=$P/data/hackathon-data

log "synthetic-only fine-tune (150 plant-aware images, same 10,000 steps) in the background"
gpu python train.py --train synth/pilot_plant_ds3 --val crops_callus_ds3/val --channels 0,1 --epochs 100 \
  --nimg-per-epoch 100 --save-dir models --name pilot_synth_only > $P/runs/ncpsi_v2/train_pilot_synth_only.log 2>&1 &
SYN=$!

log "ds1 crops (native resolution, CPU job)"
sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=psi-crops-ds1 -c 2 --mem=32G \
  --time=01:00:00 --output=$P/runs/ncpsi_v2/crops_ds1_%j.out \
  --wrap="$P/envs/psi/bin/python -u make_crops.py --root $D --split split.json --organs callus \
          --stains dapi,polyt --size 3072 --downsample 1 --out crops_callus_ds1" &
CROPS=$!

log "real-only model on ds2 val crops"
gpu python run_cellpose.py --crops crops_callus_ds2/val --out preds/crops_callus_ds2 --model "$M" --channels 0,1 \
  --diameter 0 --name pilot_real_only || log "FAIL predict ds2"
gpu python evaluate.py --gt crops_callus_ds2/val --pred preds/crops_callus_ds2/pilot_real_only --note "scale check" >/dev/null
wait $CROPS
log "real-only model on ds1 val crops"
gpu python run_cellpose.py --crops crops_callus_ds1/val --out preds/crops_callus_ds1 --model "$M" --channels 0,1 \
  --diameter 0 --name pilot_real_only || log "FAIL predict ds1"
gpu python evaluate.py --gt crops_callus_ds1/val --pred preds/crops_callus_ds1/pilot_real_only --note "scale check" >/dev/null

log "merge sweep on VAL (fine scale onto ds3), scored against ds3 GT"
C=preds/crops_callus_ds3/pilot_real_only
for fs in ds2 ds1; do
  for k in 2 3 5; do
    for cv in 0.4 0.6 0.8; do
      N=ms_${fs}_ds3_k${k}_c${cv}
      $P/envs/psi/bin/python multiscale.py --fine preds/crops_callus_${fs}/pilot_real_only --coarse $C \
        --out preds/crops_callus_ds3/$N --k $k --cover $cv >/dev/null || log "FAIL merge $N"
      $P/envs/psi/bin/python evaluate.py --gt crops_callus_ds3/val --pred preds/crops_callus_ds3/$N --note "multiscale" >/dev/null
    done
  done
done

log "results (VAL)"
$P/envs/psi/bin/python - <<'PY'
import pandas as pd
d = pd.read_csv("results.csv")
d = d[d["split"] == "val"].copy()
d["set"] = d["gt_dir"].str.extract(r"(ds\d)")[0]
d = d.drop_duplicates(["set", "run"], keep="last")
keep = d["note"].isin(["multiscale", "scale check"]) | ((d["run"] == "pilot_real_only") & (d["set"] == "ds3"))
cols = ["set", "run", "AP@0.5", "AP@0.75", "recall@0.5_small", "recall@0.5_medium", "recall@0.5_large",
        "AP@0.5_small", "n_merges", "n_splits"]
print(d.loc[keep, cols].sort_values(["set", "AP@0.5"], ascending=[False, False]).round(3).to_string(index=False))
best = d[d["note"] == "multiscale"].sort_values("AP@0.5").iloc[-1]["run"]
open("best_multiscale.txt", "w").write(best)
PY
B=$(cat best_multiscale.txt)
log "compare.py: pilot_real_only (ds3 only) vs $B"
$P/envs/psi/bin/python compare.py preds/crops_callus_ds3/pilot_real_only preds/crops_callus_ds3/$B

wait $SYN
log "synthetic-only model"
grep -E "patch share|saved" $P/runs/ncpsi_v2/train_pilot_synth_only.log | tail -2
MS=$($P/envs/psi/bin/python -c "import json; print(json.load(open('models/pilot_synth_only_trainlog.json'))['model_path'])")
gpu python run_cellpose.py --crops crops_callus_ds3/val --out preds/crops_callus_ds3 --model "$MS" --channels 0,1 \
  --diameter 0 --name pilot_synth_only || log "FAIL predict synth-only"
gpu python evaluate.py --gt crops_callus_ds3/val --pred preds/crops_callus_ds3/pilot_synth_only --note "pilot" >/dev/null
for B2 in cpsam_v2_ch01_d0 pilot_real_only; do
  log "compare.py: $B2 vs pilot_synth_only"
  $P/envs/psi/bin/python compare.py preds/crops_callus_ds3/$B2 preds/crops_callus_ds3/pilot_synth_only
done
log "multiscale done"
