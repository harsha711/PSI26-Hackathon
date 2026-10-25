#!/bin/bash
# Priority arms (user, 20:30): seeds 1-2 of B (10% calibrated v5 on all 3 specimens) right away, instead of
# waiting behind sprint_w3.sh's queue. sprint_w3.sh will skip them (done / running).
CAPS=${CAPS:-"hold:5 rtx_6000_pro:3 l40s:5 h200:2 a10:2"}
source "$(dirname "$0")/sprint_lib.sh"
for s in 1 2; do arm sp_cal10_c934_s$s --train crops_callus_ds3/train synth/cal_c934 --synth-share 0.10 --seed $s; done
wait
log "prio done"
