#!/usr/bin/env bash
# Old-split models on the organs outside the team split (im, nodule, leaf). Callus is scored by the team pipeline.
cd /ephemeral/work
PY="/ephemeral/miniforge/envs/plant/bin/python -W ignore"
until [ -f models/C_synth_plus_real ] && ! pgrep -f "scripts/train.py C_synth_plus_real" >/dev/null; do sleep 30; done
$PY scripts/eval_cellpose.py --split test --organs im nodule leaf --model models/C_synth_plus_real --tag C_synth_plus_real \
  --out results/test_results.csv > eval_C_other.out 2>&1
for m in D_real_only B_synth_only; do
  $PY scripts/eval_cellpose.py --split test --organs leaf --model models/$m --tag $m --out results/test_results.csv > eval_leaf_$m.out 2>&1
done
echo "$(date +%H:%M) OTHER-ORGAN EVALS DONE" >> queue.log
