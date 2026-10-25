#!/usr/bin/env bash
# Kill OUR train_arms.py (never another user's process) when available RAM stays below LIMIT_MB for two checks
# in a row, so the VM cannot freeze again (15 GB, no swap; it froze Fri 11:30 pm). The chain then starts the next
# experiment; the killed one has no summary.json and must be re-appended by hand.
# usage (tmux window "ramguard"): bash scripts/ram_guard.sh 500 2>&1 | tee -a logs/ram_guard.log
LIMIT_MB=${1:-500}
low=0
tick=0
echo "=== $(date +%F_%T) ram_guard started: limit ${LIMIT_MB} MB available, user $USER"
while true; do
  avail=$(awk '/MemAvailable/ {print int($2 / 1024)}' /proc/meminfo)
  if [ "$avail" -lt "$LIMIT_MB" ]; then low=$((low + 1)); else low=0; fi
  if [ "$low" -ge 2 ]; then
    pid=$(pgrep -u "$USER" -f "[t]rain_arms.py" | head -1)
    if [ -n "$pid" ]; then
      echo "=== $(date +%F_%T) available ${avail} MB < ${LIMIT_MB} MB twice: killing pid $pid: $(ps -o args= -p "$pid" | cut -c1-120)"
      kill "$pid"
      sleep 30
    fi
    low=0
  fi
  tick=$((tick + 1))
  if [ $((tick % 60)) -eq 0 ]; then echo "$(date +%F_%T) available ${avail} MB"; fi
  sleep 10
done
