#!/bin/bash
# Relaunch arms whose hold steps were killed at 19:50 (stopping the old sprint_w1.sh killed its srun children).
CAPS=${CAPS:-"hold:5 rtx_6000_pro:3 l40s:5 h200:2 a10:2"}
source "$(dirname "$0")/sprint_lib.sh"
for n in "$@"; do rm -f $SLOTS/sp-$n; done
for n in "$@"; do
  sub=$(echo $n | sed -E 's/^sp_real_(c[0-9]+)_s[0-9]$/\1/'); s=${n##*_s}
  arm $n --train crops_sub/$sub --seed $s
done
wait
log "fix done"
