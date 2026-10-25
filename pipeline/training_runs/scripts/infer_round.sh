#!/usr/bin/env bash
# Inference-only round on VALIDATION for the best checkpoint (cpdino real5 seed 0): normalization, tile size, flow threshold, niter.
cd ~/psi_work; P311="nice -n 5 /ephemeral/miniforge/envs/plant311/bin/python -I"; PY="nice -n 5 $HOME/venvs/psi/bin/python -I"
M=i_dino_real5_e100=runs/i_dino_real5_e100/models/i_dino_real5_e100
$P311 scripts/infer_sweep.py flows --model $M --samples 1,2 --factors 2,3,6 --augment 0 --tile-norm 512 --suffix __tn512
$P311 scripts/infer_sweep.py flows --model $M --samples 1,2 --factors 2,3,6 --augment 0 --bsize 768 --suffix __bs768
$PY scripts/final_select.py --set base=i_dino_real5_e100 --set tilenorm512=i_dino_real5_e100__tn512 --set bsize768=i_dino_real5_e100__bs768 --augment 0 --cpt 0.0 --ft 0.2,0.4,0.6
$PY scripts/final_select.py --set base=i_dino_real5_e100 --augment 0 --cpt 0.0 --ft 0.4 --niter 400
echo "=== INFER ROUND DONE $(date +%T)"
