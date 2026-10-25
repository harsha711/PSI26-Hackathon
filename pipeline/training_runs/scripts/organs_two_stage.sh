#!/usr/bin/env bash
# Two-stage run with other organs, exactly as run on the team VM T4 (Oct 25, 21:41-01:48 EDT):
#   stage 1: stock Cellpose-DINO on 600 synthetic pairs (GAN-refined, rescaled to 3x) + 308 real crops of leaf (PolyT),
#            im, sam, nodule, root (cell wall / DAPI), each organ rescaled to callus cell size; 30 epochs x 100 images
#   stage 2: real callus 9, 3, 4, 6, 10 at 3x, 40 epochs x 100 images (cut from 60 to finish overnight)
# data: build_multiorgan.py --out data/organs ; build_multiorgan.py --synth-src data/refined_v1_sections --synth-n 600 --out data/syn3x
cd ~/psi_work
PY="nice -n 5 $HOME/venvs/dino/bin/python -I scripts/train_arms_v3.py"
$PY --name vm_s1_multi --init-model cpdino --synth data/syn3x --synth data/organs --channels polyt --factor 3 \
    --epochs 30 --nimg-per-epoch 100 --val 1,2 --eval-factors 3
$PY --name vm_multi_real --init-model runs/vm_s1_multi/models/vm_s1_multi --real-dev 9,3,4,6,10 --channels polyt \
    --factor 3 --epochs 40 --nimg-per-epoch 100 --val 1,2 --eval-factors 3
