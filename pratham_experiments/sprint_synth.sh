#!/bin/bash
# Sprint synthetic data (CPU jobs; GPU only for the stock-Cellpose realism check):
#  1. per specimen subset (c9 c3 c4 c93 c94 c34; c934 = all 3): mesh slices sized to THAT subset's cells
#     (c934 reuses slices/mesh_ds3, sized to all 3) and 1,000 calibrated v5 images (render_cal.py) whose
#     appearance + warped geometry come only from that subset -> synth/cal_<subset>
#  2. hard-case variant on all 3 specimens (--hard 1): synth/cal_hard_c934, 1,000 images
#  3. paired preview (real | v4 | v5 on the same real masks), realism statistics (TRAIN only), stock-Cellpose
#     realism check, contact sheets -> figs/sprint/, runs_realism/
source "$(dirname "$0")/sprint_lib.sh"
D=$P/data/hackathon-data
IM=$(ls $D/im/3d/im_tip_*.ply | tr '\n' ' ')
SAM="$D/sam/3d/sam_1.ply $D/sam/3d/sam_2.ply"
ROOT=$D/root/3d/root.ply
NAMES=$(for m in $IM $SAM $ROOT; do basename $m; done | tr '\n' ' ')
mkdir -p figs/sprint runs_realism

make_set() {   # subset
  local s=$1 C SL
  C=$(subdir $s)
  if [ $s = c934 ]; then SL=slices/mesh_ds3/all
  else
    SL=slices/sub_$s/all
    if [ ! -d $SL ]; then
      cpu sl-$s "$PYL -u mesh_slice.py --meshes $IM --scale-from $C --n-per-mesh 12 --workers 16 --seed 1 --out slices/sub_$s/im \
        && $PYL -u mesh_slice.py --meshes $SAM $ROOT --scale-from $C --n-per-mesh 30 --workers 3 --seed 2 --out slices/sub_$s/other" \
        || { log "FAIL slicing $s"; return 1; }
      mkdir -p $SL; ( cd $SL && for f in ../im/*_img_masks.tif ../other/*_img_masks.tif; do ln -sf $f .; done )
      log "slices/sub_$s: $(ls $SL | wc -l) slices"
    fi
  fi
  [ -s synth/cal_$s/synth_manifest.json ] || cpu rc-$s "$PYL -u render_cal.py --calibrate $C --real-masks $C --mesh-masks $SL \
      --mesh-sources $NAMES --n 1000 --workers 16 --seed 21 --out synth/cal_$s" || { log "FAIL render $s"; return 1; }
  log "synth/cal_$s: $(ls synth/cal_$s | grep -c _img.tif) images"
}

log "sprint synth: calibrated sets per subset"
make_set c934 &
( [ -s synth/cal_hard_c934/synth_manifest.json ] || cpu rc-hard "$PYL -u render_cal.py --calibrate crops_callus_ds3/train \
    --real-masks crops_callus_ds3/train --mesh-masks slices/mesh_ds3/all --mesh-sources $NAMES --hard 1 --n 1000 --workers 16 \
    --seed 22 --out synth/cal_hard_c934"; log "synth/cal_hard_c934: $(ls synth/cal_hard_c934 | grep -c _img.tif) images" ) &
cpu prev "$PYL render_cal.py --calibrate crops_callus_ds3/train --paired-preview figs/sprint/paired_real_v4_v5.png --n 6 --seed 3" &
for s in c9 c3 c4 c93 c94 c34; do make_set $s & sleep 1; done
wait
log "sets done"

log "stock cpsam_v2 realism check on the new sets (old sets + real train crops were scored at 14:48)"
for t in cal_c934 cal_hard_c934; do
  ( g=$(pick_gpu); gpuj $g sp-real-$t bash realism_job.sh $t synth/$t --area-scale 9; log "realism $t done" ) &
  sleep 3
done
cpu stats "$PYL realism_stats.py --sets real=crops_callus_ds3/train old_mesh=synth/mesh_plant_ds3 old_pilot=synth/pilot_plant_ds3 \
    naive_mesh=synth/mesh_naive_ds3 new=synth/cal_c934 new_hard=synth/cal_hard_c934 --ref real --max-images 150 \
    --out runs_realism/c934" &
cpu stats-sub "for s in c9 c3 c4 c93 c94 c34; do $PYL realism_stats.py --sets real=crops_sub/\$s new=synth/cal_\$s --ref real \
    --max-images 150 --out runs_realism/\$s; done" &
wait
log "contact sheets"
cpu sheets "for t in cal_c934 cal_hard_c934 mesh_plant_ds3 pilot_plant_ds3 cal_c9 cal_c3 cal_c4; do \
    m=preds_realism/stock_\${t%_ds3}; [ -d \$m ] || m=preds_realism/stock_\$t; \
    $PYL synth_sheets.py --set \$t=synth/\$t --metrics \$m --out figs/sprint/sheets --n 24; done; \
    $PYL synth_sheets.py --set real_train=crops_callus_ds3/train --metrics preds_realism/stock_real_train --out figs/sprint/sheets --n 18; \
    $PYL synth_sheets.py --compare real=crops_callus_ds3/train old_v4=synth/mesh_plant_ds3 new_v5=synth/cal_c934 \
      new_v5_hard=synth/cal_hard_c934 --out figs/sprint/sheets --n 6"
log "realism table"
$PYL - <<'PY'
import pandas as pd
d = pd.read_csv("realism.csv")
d = d.drop_duplicates("note", keep="last")
cols = [c for c in ["note", "n_crops", "AP@0.5", "AP@0.75", "recall@0.5_small", "recall@0.5_medium", "recall@0.5_large"] if c in d]
print(d[cols].round(3).to_string(index=False))
PY
log "synth done"
