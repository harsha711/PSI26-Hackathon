#!/bin/bash
# Final comparison (2026-10-24 ~16:00) on the best recipe so far: the 18 crops of 1024 px at 3x
# (crops_callus_ds3/train, callus 9/3/4), init cpsam, DAPI + PolyT, 100 patches/epoch, batch 1. 3 seeds per arm:
#   fr_real_e100   real-only 100 ep           (seed spread of the chosen model; s0 = mesh_real_only's recipe)
#   fr_real_e200   real-only 200 ep           (longer)
#   fr_real_e300   real-only 300 ep           (longer)
#   fr_mix_e200    real + mesh plant-aware synthetic 50%, 200 ep   (same steps as fr_real_e200)
#   fr_two_stage   mesh pretrain 100 ep (seed 0, 600 images) -> real 100 ep   (same steps as fr_real_e200)
# Each run is its own 2 h L40S job (checkpoint every 50 ep), then team_eval on VAL 1,2,6,10 (3x, two-pass,
# ds2 + ds3). Re-running skips anything already trained or scored. Ends with the seed-averaged ranking
# (rank_val.py) and "final done". TEST untouched. 500-epoch runs on the H100: final_h100.sh.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
D=$P/data/hackathon-data
cd $V
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl PSI_CALLUS_ROOT=$D/callus PSI_EVAL_CACHE=$V/cache_evalkit
PY=$P/envs/psi/bin/python
log() { echo "$(date '+%F %T') $*"; }
gpuj() { local n=$1; shift; sbatch --wait --job-name=$n -p gpu_partners --qos=short_gpu --gres=gpu:l40s:1 --time=01:55:00 \
          --cpus-per-task=8 --mem=64G --output=$P/runs/ncpsi_v2/${n}_%j.out hazel_job.sh "$@"; }
ck() { $PY -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }
TR="python train.py --val crops_callus_ds3/val --channels 0,1 --nimg-per-epoch 100 --init cpsam --save-dir models --save-every 50"
TE="--samples 1,2,6,10 --factors 2,3,6 --out runs_team"
REAL=crops_callus_ds3/train

train_score() {   # name train-args...   (a later --init overrides the default cpsam)
  local n=$1 m; shift
  if [ -s models/${n}_trainlog.json ]; then log "$n: already trained"
  else log "train $n"; gpuj tr-$n $TR "$@" --name $n > /dev/null; fi
  m=$(ck $n) || { log "FAIL training $n"; return 1; }
  if [ -s runs_team/$n/summary.json ]; then log "$n: already scored"; return 0; fi
  gpuj te-$n python team_eval.py --model "$m" --channels dapi+polyt --tag $n $TE > /dev/null
  [ -s runs_team/$n/summary.json ] && log "scored $n: $(ap $n)" || log "FAIL scoring $n"
}
ap() {   # AP@0.5 per mode on VAL 1,2,6,10
  $PY - "$1" <<'PY'
import json, sys
s = json.load(open(f"runs_team/{sys.argv[1]}/summary.json"))["val_1_2_6_10"]
print(" ".join(f"{k} {v['all_AP50']:.3f}" for k, v in s.items()))
PY
}

log "final: 5 arms x 3 seeds on the 18-crop recipe"
for s in 0 1 2; do
  train_score fr_real_e100_s$s --train $REAL --epochs 100 --seed $s &
  train_score fr_real_e200_s$s --train $REAL --epochs 200 --seed $s &
  train_score fr_real_e300_s$s --train $REAL --epochs 300 --seed $s &
  train_score fr_mix_e200_s$s --train $REAL synth/mesh_plant_ds3 --synth-share 0.5 --epochs 200 --seed $s &
done
(
  train_score fr_pretrain_mesh --train synth/mesh_pre_ds3 --epochs 100 --seed 0 || exit 1
  PRE=$(ck fr_pretrain_mesh)
  for s in 0 1 2; do train_score fr_two_stage_s$s --train $REAL --init $PRE --epochs 100 --seed $s & done
  wait
) &
wait

log "results (seed mean +- sd; all 4 VAL samples, then VAL 1 + 2)"
$PY rank_val.py --group val_1_2_6_10 | tee runs_team/final_rank_val_1_2_6_10.md
$PY rank_val.py --group team_val_1_2 | tee runs_team/final_rank_val_1_2.md
log "final done"
