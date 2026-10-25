#!/usr/bin/env bash
# Two-pass merge (3x fine + 6x coarse) on validation for the H100 arms; thresholds as in the stock baseline sweep.
cd ~/psi_work
for r in real_only_polyt h100_ours_synth_only_polyt h100_ours_synth_plus_real_polyt; do
  CUDA_VISIBLE_DEVICES="" nice -n 19 ~/venvs/psi/bin/python -I scripts/merge_passes.py --preds runs/$r/preds --tag $r     --samples 1,2 --channels polyt --fine 3 --coarse 6 --area-thr 30000,50000,100000,200000 --out runs/$r/merge_val.json
done
CUDA_VISIBLE_DEVICES="" nice -n 19 ~/venvs/psi/bin/python -I scripts/merge_passes.py --preds runs/h100_ours_synth_plus_real_both/preds   --tag h100_ours_synth_plus_real_both --samples 1,2 --channels polyt+dapi --fine 3 --coarse 6 --area-thr 30000,50000,100000,200000   --out runs/h100_ours_synth_plus_real_both/merge_val.json
echo MERGES DONE
