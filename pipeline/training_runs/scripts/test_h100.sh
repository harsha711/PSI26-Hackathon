#!/usr/bin/env bash
# Final TEST (5,7,8,11), scored once; settings frozen on val. Two-pass threshold = best on val per model.
cd ~/psi_work; PY="$HOME/venvs/psi/bin/python -I"
run() { tag=$1; model=$2; ch=$3; thr=$4
  if [ -n "$model" ]; then $PY scripts/eval_test.py --tag $tag --model $model --channels $ch --factors 3,6
  else $PY scripts/eval_test.py --tag $tag --channels $ch --factors 3,6; fi
  CUDA_VISIBLE_DEVICES="" $PY scripts/merge_passes.py --preds runs_test/preds --tag $tag --samples 5,7,8,11 --channels $ch --fine 3 --coarse 6 --area-thr $thr --out runs_test/merge_$tag.json; }
run stock "" polyt 30000
run real_only_polyt runs/real_only_polyt/models/real_only_polyt polyt 50000
run h100_ours_synth_only_polyt runs/h100_ours_synth_only_polyt/models/h100_ours_synth_only_polyt polyt 100000
run h100_ours_synth_plus_real_polyt runs/h100_ours_synth_plus_real_polyt/models/h100_ours_synth_plus_real_polyt polyt 50000
run h100_ours_pretrain_then_real_polyt runs/h100_ours_pretrain_then_real_polyt/models/h100_ours_pretrain_then_real_polyt polyt 50000
run h100_naive_synth_only_polyt runs/h100_naive_synth_only_polyt/models/h100_naive_synth_only_polyt polyt 100000
run h100_ours_synth_plus_real_both runs/h100_ours_synth_plus_real_both/models/h100_ours_synth_plus_real_both polyt+dapi 100000
echo TEST DONE
