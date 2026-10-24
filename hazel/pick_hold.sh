#!/bin/bash
# Waits for the first of two psi-hold jobs to start, cancels the other (H100 wins a tie).
#   bash jobs/pick_hold.sh <A30_JOBID> <H100_JOBID>
# The winner's id goes to runs/hold/CURRENT, so steps can use: srun --jobid=$(cat runs/hold/CURRENT) --overlap ...
P=/gpfs_common/share01/nwiai/psi_hackathon
A=$1 H=$2
while :; do
  sa=$(squeue -h -j "$A" -o %T 2>/dev/null) sh=$(squeue -h -j "$H" -o %T 2>/dev/null)
  if [ "$sh" = RUNNING ]; then W=$H L=$A; elif [ "$sa" = RUNNING ]; then W=$A L=$H
  elif [ -z "$sa$sh" ]; then echo "$(date '+%F %T') both jobs gone"; exit 1
  else echo "$(date '+%F %T') a30=$A:${sa:-gone} h100=$H:${sh:-gone}  est start: $(squeue -h -j $A,$H --start -o '%i=%S' | tr '\n' ' ')"; sleep 60; continue; fi
  scancel "$L" 2>/dev/null
  echo "$W" > $P/runs/hold/CURRENT
  echo "$(date '+%F %T') RUNNING $W on $(squeue -h -j $W -o '%N %b'); cancelled $L"
  for _ in $(seq 60); do grep -q "^holding" $P/runs/hold/psi-hold-*_$W.out 2>/dev/null && break; sleep 5; done
  cat $P/runs/hold/psi-hold-*_$W.out
  exit 0
done
