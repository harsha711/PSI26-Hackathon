#!/bin/bash
# One sprint arm inside a GPU job (run via hazel_job.sh, which sets $PY):
#   train (skipped if models/<name>_trainlog.json exists) -> team evalkit on VAL 1,2,6,10 (3x + team two-pass,
#   the official ranking) -> lenient evaluate.py on the 18 VAL crops at ds3 (diagnostic, results_sprint.csv).
#   bash arm_job.sh NAME [train.py args...]      later args override the defaults below (argparse: last wins)
# Recipe = the final real-only recipe: init cpsam, DAPI + PolyT, 100 epochs x 100 patches, batch 1 (10,000 steps).
set -uo pipefail
N=$1; shift
P=/gpfs_common/share01/nwiai/psi_hackathon
cd $P/code/ncpsi_v2
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl PSI_CALLUS_ROOT=$P/data/hackathon-data/callus PSI_EVAL_CACHE=$P/code/ncpsi_v2/cache_evalkit
if [ ! -s models/${N}_trainlog.json ]; then
  $PY train.py --val crops_callus_ds3/val --channels 0,1 --nimg-per-epoch 100 --init cpsam --save-dir models \
    --epochs 100 "$@" --name $N || { echo "FAIL train $N"; exit 1; }
fi
M=$($PY -c "import json; print(json.load(open('models/${N}_trainlog.json'))['model_path'])")
[ -s runs_team/$N/summary.json ] || $PY team_eval.py --model "$M" --channels dapi+polyt --tag $N \
  --samples 1,2,6,10 --factors 3,6 --out runs_team || echo "FAIL team_eval $N"
[ -s preds/crops_callus_ds3/$N/summary.json ] || { $PY run_cellpose.py --crops crops_callus_ds3/val \
  --out preds/crops_callus_ds3 --model "$M" --channels 0,1 --diameter 0 --name $N \
  && $PY evaluate.py --gt crops_callus_ds3/val --pred preds/crops_callus_ds3/$N --log results_sprint.csv \
  --note sprint; } || echo "FAIL lenient $N"
echo "arm done $N"
