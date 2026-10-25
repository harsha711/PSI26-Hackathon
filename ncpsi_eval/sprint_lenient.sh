#!/bin/bash
# Lenient evaluate.py (diagnostic kit) for the earlier final candidates, so every important candidate has both
# kits side by side. Models are trained and team-scored already: arm_job.sh only adds the lenient pass. A10 only.
CAPS="a10:3"
source "$(dirname "$0")/sprint_lib.sh"
for f in fr_real_e100 fr_two_stage fr_mix_e200 fr_real_e200; do
  for s in 0 1 2; do arm ${f}_s$s; done
done
wait
log "lenient done"
