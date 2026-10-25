#!/bin/bash
# Keep the first long hold (gpu partition, 6 h) and the first short hold (gpu_partners, 2 h) that start;
# cancel the other candidates. Writes runs/hold/CURRENT (long, or short until a long one starts) and
# runs/hold/SHORT.   bash jobs/pick_holds.sh "<long ids>" "<short ids>"
P=/gpfs_common/share01/nwiai/psi_hackathon
LONG=($1) SHORT=($2)
long="" short=""
st() { squeue -h -j "$1" -o %T 2>/dev/null; }
while :; do
  if [ -z "$short" ]; then
    for j in "${SHORT[@]}"; do [ "$(st $j)" = RUNNING ] && { short=$j; break; }; done
    if [ -n "$short" ]; then
      for j in "${SHORT[@]}"; do [ $j != $short ] && scancel $j; done
      echo $short > $P/runs/hold/SHORT
      [ -z "$long" ] && echo $short > $P/runs/hold/CURRENT
      echo "$(date '+%F %T') short hold RUNNING $short on $(squeue -h -j $short -o '%N %b')"
    fi
  fi
  if [ -z "$long" ]; then
    for j in "${LONG[@]}"; do [ "$(st $j)" = RUNNING ] && { long=$j; break; }; done
    if [ -n "$long" ]; then
      for j in "${LONG[@]}"; do [ $j != $long ] && scancel $j; done
      echo $long > $P/runs/hold/CURRENT
      echo "$(date '+%F %T') long hold RUNNING $long on $(squeue -h -j $long -o '%N %b')"
    fi
  fi
  [ -n "$long" ] && [ -n "$short" ] && exit 0
  alive=$(for j in "${LONG[@]}" "${SHORT[@]}"; do st $j; done | grep -c -E "PENDING|RUNNING")
  [ "$alive" -eq 0 ] && { echo "$(date '+%F %T') no candidates left"; exit 1; }
  echo "$(date '+%F %T') waiting: $(for j in "${LONG[@]}" "${SHORT[@]}"; do echo -n "$j:$(st $j) "; done)"
  sleep 30
done
