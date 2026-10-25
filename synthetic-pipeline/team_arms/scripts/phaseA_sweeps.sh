#!/usr/bin/env bash
# Phase A, stage 2 only (flows already saved): threshold x augmentation x scale sweeps, singles and ensembles.
# Runs on the GPU after the training chain (4 jobs, ~6 GB each); resumable.
cd ~/psi_work; PY="$HOME/venvs/psi/bin/python -I"
G="--samples 1,2 --factors 2,3,6 --augment 0,1 --cpt=-1.0,-0.5,0.0,0.5 --ft=0.4,0.6"
{
for m in stock real_only_polyt real_only_polyt_s1 real_only_polyt_s2 h100_ours_pretrain_then_real_polyt h100_ours_pretrain_then_real_polyt_s1 h100_ours_pretrain_then_real_polyt_s2 h100_ours_synth_plus_real_polyt h100_ours_synth_only_polyt; do
  echo "--members $m"; done
echo "--members real_only_polyt,real_only_polyt_s1,real_only_polyt_s2 --name ens_real_only"
echo "--members h100_ours_pretrain_then_real_polyt,h100_ours_pretrain_then_real_polyt_s1,h100_ours_pretrain_then_real_polyt_s2 --name ens_pretrain"
echo "--members real_only_polyt,real_only_polyt_s1,real_only_polyt_s2,h100_ours_pretrain_then_real_polyt,h100_ours_pretrain_then_real_polyt_s1,h100_ours_pretrain_then_real_polyt_s2 --name ens_all6"
} | xargs -P 4 -I{} sh -c "nice -n 10 $PY scripts/infer_sweep.py sweep {} $G >> logs/sweeps_all.log 2>&1"
echo "=== PHASE A SWEEPS DONE $(date +%T)"
