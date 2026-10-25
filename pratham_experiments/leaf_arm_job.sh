#!/bin/bash
# One leaf-experiment arm inside a GPU job (hazel_job.sh sets $PY):
#   train (skipped if models/<name>_trainlog.json exists; "stock_*" = stock cpsam_v2, no training) -> strict team
#   evalkit on callus VAL 1,2,6,10 (3x + team two-pass) -> leaf_eval.py on the held-out leaf/leaves (logged TEST access).
#   bash leaf_arm_job.sh NAME LEAVES [train.py args...]    later args override the defaults (argparse: last wins)
# Recipe = the final real-only recipe: init cpsam, DAPI + PolyT, 100 epochs x 100 patches, batch 1 (10,000 steps).
set -uo pipefail
N=$1; LV=$2; shift 2
P=/gpfs_common/share01/nwiai/psi_hackathon
cd $P/code/ncpsi_v2
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl PSI_CALLUS_ROOT=$P/data/hackathon-data/callus PSI_EVAL_CACHE=$P/code/ncpsi_v2/cache_evalkit
if [[ $N == stock_* ]]; then
  M=cpsam_v2
else
  if [ ! -s models/${N}_trainlog.json ]; then
    $PY train.py --val crops_callus_ds3/val --channels 0,1 --nimg-per-epoch 100 --init cpsam --save-dir models \
      --epochs 100 "$@" --name $N || { echo "FAIL train $N"; exit 1; }
  fi
  M=$($PY -c "import json; print(json.load(open('models/${N}_trainlog.json'))['model_path'])")
  [ -s runs_team/$N/summary.json ] || $PY team_eval.py --model "$M" --channels dapi+polyt --tag $N \
    --samples 1,2,6,10 --factors 3,6 --out runs_team || echo "FAIL team_eval $N"
fi
[ -s runs_leaf/scores/$N/summary.json ] || $PY leaf_eval.py --model "$M" --tag $N --leaves $LV --final \
  || { echo "FAIL leaf_eval $N"; exit 1; }
echo "arm done $N"
