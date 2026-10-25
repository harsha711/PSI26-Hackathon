#!/bin/bash
# Backup copies of failure-targeted seeds 0-1 (23:20): the originals run CPU-limited in the H100 hold, which ends
# at 00:20. Identical recipe and seed, separate name (sp_tgt25b_*) so the two copies never write the same files.
# sprint_report.py uses sp_tgt25_* and falls back to sp_tgt25b_* only if the original did not finish.
CAPS=${CAPS:-"l40s:4 h200:2"}
source "$(dirname "$0")/sprint_lib.sh"
for s in 0 1; do
  arm sp_tgt25b_c934_s$s --train crops_callus_ds3/train synth/tgt_c934 --synth-share 0.25 --seed $s
done
wait
log "tgtb done"
