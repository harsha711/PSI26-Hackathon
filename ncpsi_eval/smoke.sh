#!/bin/bash
# 2-epoch smoke test: train.py, then run_cellpose.py (cpsam + the smoke checkpoint) on 3 VAL crops.
# Only checks that the code runs against real Cellpose; nothing is scored or logged to results.csv.
#   srun --jobid=<HOLD> --overlap bash .../jobs/in_hold.sh bash smoke.sh crops_callus_ds2
#   sbatch --gres=gpu:l40s:1 -p gpu_partners --qos=short_gpu --time=01:00:00 hazel_job.sh bash smoke.sh crops_callus_ds2
set -euo pipefail
C=${1:-crops_callus_ds2}
PY=${PY:-python}
cd "$(dirname "$0")"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
rm -rf smoke models_smoke preds_smoke
mkdir -p smoke/val
# first crop of up to 3 different val samples
declare -A seen
for f in "$C"/val/*_img.tif; do
  s=$(basename "$f"); s=${s%_y*}
  [ -n "${seen[$s]:-}" ] && continue
  seen[$s]=1
  ln -s "$PWD/$f" "$PWD/${f%_img.tif}_img_masks.tif" smoke/val/
  [ ${#seen[@]} -ge 3 ] && break
done
ln -s "$PWD/$C/manifest.csv" smoke/manifest.csv
ls smoke/val

t=$SECONDS
$PY train.py --train "$C/train" --val "$C/val" --channels 0,1 --epochs 2 --name smoke_2ep --save-dir models_smoke
echo "train: $((SECONDS - t)) s"
CK=$($PY -c "import json; print(json.load(open('models_smoke/smoke_2ep_trainlog.json'))['model_path'])")
t=$SECONDS
$PY run_cellpose.py --crops smoke/val --out preds_smoke --channels 0,1 --diameter 0
$PY run_cellpose.py --crops smoke/val --out preds_smoke --model "$CK" --channels 0,1 --name smoke_2ep
echo "predict: $((SECONDS - t)) s"
echo SMOKE_OK
