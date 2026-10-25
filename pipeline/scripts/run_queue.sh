#!/usr/bin/env bash
# GPU queue: fine-tune -> evaluate on the held-out test split, one experiment at a time.
# Each line: <experiment name> <datasets...>
cd /ephemeral/work
PY="/ephemeral/miniforge/envs/plant/bin/python -W ignore"
QUEUE=(
  "D_real_only real_train"
  "B_synth_only synth_calibrated"
  "C_synth_plus_real synth_calibrated real_train"
  "K_synth_tx synth_tx"
  "L_real_tx real_train_tx"
  "E_synth_prior synth_prior"
  "F_naive naive"
  "G_abl_no_optics abl_no_optics"
  "H_abl_no_nuclei abl_no_nuclei"
  "I_abl_no_artifacts abl_no_artifacts"
  "J_abl_no_vacuoles abl_no_vacuoles"
)
for job in "${QUEUE[@]}"; do
  set -- $job; name=$1; shift
  for ds in "$@"; do until [ -f datasets/$ds/manifest.csv ]; do sleep 30; done; done
  while pgrep -f "scripts/train.py" >/dev/null; do sleep 30; done
  if [ ! -f models/$name ]; then
    $PY scripts/train.py $name --datasets "$@" --epochs 100 > train_$name.out 2>&1
  fi
  if [[ $name == *_tx ]]; then evargs="--organs callus --channels polyt+tx"; else evargs="--organs callus im nodule"; fi
  $PY scripts/eval_cellpose.py --split test $evargs --model models/$name --tag $name \
      --out results/test_results.csv > eval_$name.out 2>&1
  echo "$(date +%H:%M) finished $name" >> queue.log
done
echo "$(date +%H:%M) QUEUE DONE" >> queue.log
