#!/bin/bash
# Copy 4 representative image + mask TIFF pairs per set into review_stage/<set>/ (for local review in Fiji etc.).
# Images are 2-channel uint16 [DAPI, PolyT]; masks are instance labels. TRAIN crops and synthetic sets only.
V=/gpfs_common/share01/nwiai/psi_hackathon/code/ncpsi_v2
cd $V
for spec in real_train=crops_callus_ds3/train old_v4_mesh=synth/mesh_plant_ds3 old_v4_pilot=synth/pilot_plant_ds3 \
            new_v5_c934=synth/cal_c934 new_v5_hard=synth/cal_hard_c934 new_v5_c3=synth/cal_c3 new_v5_c9=synth/cal_c9 \
            new_v5_c4=synth/cal_c4 new_v5_targeted=synth/tgt_c934; do
  n=${spec%%=*} d=${spec##*=}
  [ -d $d ] || continue
  mkdir -p review_stage/$n
  N=$(ls $d | grep -c '_img.tif$'); step=$(( N / 4 > 0 ? N / 4 : 1 ))   # 4 spread over the set
  ls $d | grep '_img.tif$' | awk -v s=$step 'NR % s == 1 || s == 1' | head -4 | while read f; do
    cp -n $d/$f review_stage/$n/ && cp -n $d/${f%_img.tif}_img_masks.tif review_stage/$n/
  done
done
du -sh review_stage
