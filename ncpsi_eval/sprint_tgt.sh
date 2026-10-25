#!/bin/bash
# Phase 5: failure-targeted synthetic data, TRAIN only.
#  1. LOSO: the 2-specimen real-only models (seed 0) predict the third train specimen (loso_job.sh).
#  2. loso_failures.py: unmatched cells (missed / merged / partial) get weight 5 in the per-cell appearance draw.
#  3. render_cal.py with --cell-weights and the SAME seed, masks and count as synth/cal_c934 (1,000 images): the
#     geometry is identical, only which real cells' appearance is copied changes -> synth/tgt_c934.
#  4. arms sp_tgt25_c934_s0-2 (25%, 10,000 steps), compared with sp_cal25_c934 (same ratio, budget, mask count).
source "$(dirname "$0")/sprint_lib.sh"
D=$P/data/hackathon-data
NAMES=$(for m in $(ls $D/im/3d/im_tip_*.ply) $D/sam/3d/sam_1.ply $D/sam/3d/sam_2.ply $D/root/3d/root.ply; do basename $m; done | tr '\n' ' ')
for m in c93 c94 c34; do until [ -s models/sp_real_${m}_s0_trainlog.json ]; do sleep 60; done; done
if [ ! -d preds_loso/c34_on_c9 ] || [ ! -d preds_loso/c93_on_c4 ] || [ ! -d preds_loso/c94_on_c3 ]; then
  g=$(pick_gpu); log "LOSO predictions on $g"; gpuj $g sp-loso bash loso_job.sh
fi
cpu loso "$PYL loso_failures.py --pairs crops_sub/c4=preds_loso/c93_on_c4 crops_sub/c3=preds_loso/c94_on_c3 \
  crops_sub/c9=preds_loso/c34_on_c9 --out runs_realism/loso --w-miss 5" || { log "FAIL loso_failures"; exit 1; }
cat runs_realism/loso_summary.md
[ -s synth/tgt_c934/synth_manifest.json ] || cpu rc-tgt "$PYL -u render_cal.py --calibrate crops_callus_ds3/train \
  --real-masks crops_callus_ds3/train --mesh-masks slices/mesh_ds3/all --mesh-sources $NAMES --cell-weights runs_realism/loso_weights.csv \
  --n 1000 --workers 16 --seed 21 --out synth/tgt_c934" || { log "FAIL render tgt"; exit 1; }
log "synth/tgt_c934: $(ls synth/tgt_c934 | grep -c _img.tif) images"
cpu sheets-tgt "$PYL synth_sheets.py --set tgt_c934=synth/tgt_c934 --out figs/sprint/sheets --n 24" &
for s in 0 1 2; do
  arm sp_tgt25_c934_s$s --train crops_callus_ds3/train synth/tgt_c934 --synth-share 0.25 --seed $s
done
wait
log "tgt done"
