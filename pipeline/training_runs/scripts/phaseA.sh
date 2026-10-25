#!/usr/bin/env bash
# Phase A: inference-side tuning on VALIDATION 1,2 (thresholds, test-time augmentation, ensembles, scales).
cd ~/psi_work; PY="$HOME/venvs/psi/bin/python -I"
M="stock real_only_polyt real_only_polyt_s1 real_only_polyt_s2 h100_ours_pretrain_then_real_polyt h100_ours_pretrain_then_real_polyt_s1 h100_ours_pretrain_then_real_polyt_s2 h100_ours_synth_plus_real_polyt h100_ours_synth_only_polyt"
args=""; for m in $M; do [ $m = stock ] && args="$args --model stock=stock" || args="$args --model $m=runs/$m/models/$m"; done
$PY scripts/infer_sweep.py flows $args --samples 1,2 --factors 2,3,6 --augment 0,1
echo "=== flows done $(date +%T)"
G="--samples 1,2 --factors 2,3,6 --augment 0,1 --cpt -1.0,-0.5,0.0,0.5 --ft 0.4,0.6"
for m in $M; do nice -n 10 $PY scripts/infer_sweep.py sweep --members $m $G > logs/sweep_$m.log 2>&1 & done
nice -n 10 $PY scripts/infer_sweep.py sweep --members real_only_polyt,real_only_polyt_s1,real_only_polyt_s2 --name ens_real_only $G > logs/sweep_ens_real.log 2>&1 &
nice -n 10 $PY scripts/infer_sweep.py sweep --members h100_ours_pretrain_then_real_polyt,h100_ours_pretrain_then_real_polyt_s1,h100_ours_pretrain_then_real_polyt_s2 --name ens_pretrain $G > logs/sweep_ens_pretrain.log 2>&1 &
nice -n 10 $PY scripts/infer_sweep.py sweep --members real_only_polyt,real_only_polyt_s1,real_only_polyt_s2,h100_ours_pretrain_then_real_polyt,h100_ours_pretrain_then_real_polyt_s1,h100_ours_pretrain_then_real_polyt_s2 --name ens_all6 $G > logs/sweep_ens_all6.log 2>&1 &
wait
echo "=== PHASE A DONE $(date +%T)"
