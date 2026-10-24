#!/usr/bin/env bash
# After the experiment queue: score every single-channel fine-tuned model on the leaf test sample.
cd /ephemeral/work
until grep -q "QUEUE DONE" queue.log 2>/dev/null; do sleep 60; done
for m in D_real_only B_synth_only C_synth_plus_real E_synth_prior F_naive G_abl_no_optics H_abl_no_nuclei I_abl_no_artifacts J_abl_no_vacuoles; do
  [ -f models/$m ] || continue
  /ephemeral/miniforge/envs/plant/bin/python -W ignore scripts/eval_cellpose.py --split test --organs leaf \
    --model models/$m --tag $m --out results/test_results.csv > eval_leaf_$m.out 2>&1
  echo "$(date +%H:%M) leaf eval $m" >> queue.log
done
echo "$(date +%H:%M) LEAF EVALS DONE" >> queue.log
