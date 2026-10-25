#!/usr/bin/env bash
# One-shot status for the 5-minute reports: R <AP50> <arm> per validation result (3x), L <arm> <elapsed> per running arm.
cd ~/psi_work
grep -hE "\] VAL \[1, 2\] f=3" logs/q_v2.log logs/q_dino.log logs/q_h100.log 2>/dev/null | sort -u \
  | sed -E 's/^\[([^]]+)\] VAL \[1, 2\] f=3: AP50=([0-9.]+).*/R \2 \1/'
for pid in $(pgrep -f "scripts/train_arms_v3.py --name" | sort -n); do
  name=$(tr '\0' ' ' < /proc/$pid/cmdline | grep -oE -- "--name [^ ]+" | cut -d' ' -f2)
  [ -n "$name" ] && echo "L $name $(ps -o etime= -p $pid | tr -d ' ')"
done
grep -q "SWEEPS DONE" logs/phaseA.log 2>/dev/null && echo "S sweeps done"
echo "Q $(tmux ls 2>/dev/null | grep -c '^train_') training sessions"
