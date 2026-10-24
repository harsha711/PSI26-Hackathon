#!/usr/bin/env bash
# Build synthetic training sets with the frozen renderer v1 (tmux window "synth" on hack04). CPU only.
# Sets that need no real data come first (recursive tissues, mesh sections; plain and naive renderer);
# the real-geometry sets wait until warm_cache.py has cached the 3x development masks.
# Tissue/section masks are made at the 4x working scale: zoom 4/3 and renderer lengths x4/3 for 3x training.
# Naive sets reuse the same seeds, so they contain the same mask crops as the plain sets.
set -u
cd ~/psi_work
export CUDA_VISIBLE_DEVICES=""
py() { nice -n 15 ~/venvs/psi/bin/python -I "$@"; }
log() { echo "=== $(date +%F_%T) $*"; }
B=scripts/build_synth_dataset.py
Z="--mask-zoom 1.3333"
S="--px-scale 1.3333"
log "synth_tissue + synth_sections"
py $B --masks 'tissue/masks/tissue_*.tif' $Z $S --n 300 --out data/synth_tissue &
py $B --masks 'sections/masks/sec_*.tif' $Z $S --n 300 --out data/synth_sections &
wait
log "naive_tissue + naive_sections"
py $B --masks 'tissue/masks/tissue_*.tif' $Z --n 300 --naive --out data/naive_tissue &
py $B --masks 'sections/masks/sec_*.tif' $Z --n 300 --naive --out data/naive_sections &
wait
log "waiting for cached 3x development masks"
until [ -f cache/msk_callus_9_f3.npy ] && [ -f cache/msk_callus_3_f3.npy ] && [ -f cache/msk_callus_4_f3.npy ]; do sleep 30; done
log "synth_realgeom + naive_realgeom"
py $B --real-dev 9,3,4 --factor 3 $S --n 200 --out data/synth_realgeom &
py $B --real-dev 9,3,4 --factor 3 --n 200 --naive --out data/naive_realgeom &
wait
log "synth builds done"
