#!/bin/bash
# Realism check (organizer hint, 2026-10-24): run the SAME stock model (cpsam_v2, DAPI+PolyT, ds3) on
# real TRAIN crops and on our synthetic sets, and score each against its own masks. If the fakes are
# realistic, stock Cellpose should find them about as hard as the real images. The pilot sets were
# rendered on the same 18 train masks as the real crops, so real vs pilot is a paired comparison.
# Runs inside a held GPU: bash realism.sh <hold job id>. Writes realism.csv. No VAL/TEST images.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
cd $V
export TMPDIR=$P/tmp
H=$1
log() { echo "$(date '+%F %T') $*"; }
run() {   # tag crops [evaluate args]
  local t=$1 c=$2; shift 2
  log "stock cpsam_v2 on $c"
  srun --jobid=$H --overlap bash $P/jobs/in_hold.sh python run_cellpose.py --crops $c --out preds_realism \
    --model cpsam_v2 --channels 0,1 --diameter 0 --name stock_$t > $P/runs/ncpsi_v2/realism_$t.log 2>&1 \
    && srun --jobid=$H --overlap bash $P/jobs/in_hold.sh python evaluate.py --gt $c --pred preds_realism/stock_$t \
         --log realism.csv --note "realism $t" "$@" >> $P/runs/ncpsi_v2/realism_$t.log 2>&1 \
    || log "FAIL $t (runs/ncpsi_v2/realism_$t.log)"
  tail -n 3 $P/runs/ncpsi_v2/realism_$t.log
}
run real_train crops_callus_ds3/train
run pilot_plant synth/pilot_plant_ds3 --area-scale 9
run pilot_naive synth/pilot_naive_ds3 --area-scale 9
run mesh_plant synth/mesh_plant_ds3 --area-scale 9
run mesh_naive synth/mesh_naive_ds3 --area-scale 9
log "realism done"
