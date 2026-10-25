#!/bin/bash
# Shared helpers for the synthetic-usefulness sprint (2026-10-24 evening). Source it from a driver.
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
cd $V
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl
PYL=$P/envs/psi/bin/python
log() { echo "$(date '+%F %T') $*"; }
MAXJ=${MAXJ:-10}          # GPU jobs in flight from one driver (the L40S quota is shared with the team)

# Hazel needs a typed GPU request. Spread sprint jobs over the big gpu_partners GPUs under per-type caps
# (counted over our own sp-* jobs, running or pending); no A10 (slow), A100 node refuses our account.
# The short_gpu group caps (L40S 8, H200 4, RTX 6000 Pro 12) are shared with all partner groups, so they are
# often full. "hold" = run inside our running H100 hold (shared with final_h100.sh; 81 GB, ~20 GB used) while
# it has > 90 min left. A30 is too slow for fp32 training (~1/9 of an L40S): not used here.
# 21:10: the hold has only 8 CPUs and an `srun --overlap` step gets 1 CPU by default: 7 steps ran at ~15% of a
# core each with the H100 at 0% (75 min, unfinished). Hold steps now get HOLD_CPUS cores, at most 2 at a time.
# hold_slots2: drivers started before this change still count the blocked hold_slots/ and stay off the hold.
CAPS=${CAPS:-"hold:2 l40s:6 h200:2 rtx_6000_pro:5 a10:2"}
HOLD=${HOLD:-1536616}
HOLD_CPUS=${HOLD_CPUS:-4}
SLOTS=$P/runs/ncpsi_v2/sprint/hold_slots2
mkdir -p $SLOTS
hold_left_min() {   # minutes left on the hold (0 if not running)
  local l; l=$(squeue -h -j $HOLD -t R -o %L 2>/dev/null)
  [ -z "$l" ] && { echo 0; return; }
  echo "$l" | awk -F'[-:]' '{ if (NF==4) print $1*1440+$2*60+$3; else if (NF==3) print $1*60+$2; else print $1 }'
}
pick_gpu() {
  local tc t c
  while true; do
    for tc in $CAPS; do
      t=${tc%%:*}
      if [ $t = hold ]; then
        [ "$(hold_left_min)" -gt 90 ] || continue
        for f in $SLOTS/sp-*; do   # drop slots of finished arms (a killed driver leaves them behind)
          [ -e "$f" ] || continue; f=${f##*/sp-}
          [ -s runs_team/$f/summary.json ] && [ -s preds/crops_callus_ds3/$f/summary.json ] && rm -f $SLOTS/sp-$f
        done
        c=$(ls $SLOTS | wc -l)
      else
        c=$(squeue -u $USER -h -o "%b %j" | grep -c "gpu:$t:.* sp-" || true)
      fi
      [ "$c" -lt "${tc##*:}" ] && { echo $t; return; }
    done
    sleep 20
  done
}
gpuj() {   # gputype name cmd...
  local g=$1 n=$2 q="-p gpu_partners --qos=short_gpu --time=01:55:00" rc; shift 2
  if [ $g = hold ]; then
    : > $SLOTS/$n                     # (touch is not allowed on the login nodes)
    # nohup: closing the driver's tmux session must not hang up (and kill) the step
    nohup srun --jobid=$HOLD --overlap --cpus-per-task=$HOLD_CPUS bash $P/jobs/in_hold.sh "$@" > $P/runs/ncpsi_v2/sprint/${n}_hold.out 2>&1; rc=$?
    rm -f $SLOTS/$n
    return $rc
  fi
  nohup sbatch --wait --job-name=$n $q --gres=gpu:$g:1 \
    --cpus-per-task=6 --mem=64G --output=$P/runs/ncpsi_v2/sprint/${n}_%j.out hazel_job.sh "$@" > /dev/null
}
cpu() {    # name "command"
  local n=$1; shift
  sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=$n -c 16 --mem=64G --time=02:00:00 \
    --output=$P/runs/ncpsi_v2/sprint/${n}_%j.out --wrap="$*" > /dev/null
}
subdir() { [ $1 = c934 ] && echo crops_callus_ds3/train || echo crops_sub/$1; }   # labelled specimens of a subset
throttle() { while [ "$(jobs -rp | wc -l)" -ge $MAXJ ]; do sleep 20; done; }
arm() {    # name train-args...   (train + both evals in one GPU job; skips what is done)
  local n=$1 g; shift
  if [ -s runs_team/$n/summary.json ] && [ -s preds/crops_callus_ds3/$n/summary.json ]; then log "$n: done already"; return; fi
  if squeue -u $USER -h -o %j | grep -qx "sp-$n" || [ -e $SLOTS/sp-$n ]; then log "$n: running already"; return; fi
  throttle; g=$(pick_gpu)
  ( log "start $n on $g"; gpuj $g sp-$n bash arm_job.sh $n "$@"
    if [ ! -s runs_team/$n/summary.json ] || [ ! -s preds/crops_callus_ds3/$n/summary.json ]; then   # one retry
      g=$(pick_gpu); log "retry $n on $g"; gpuj $g sp-$n bash arm_job.sh $n "$@"; fi
    [ -s runs_team/$n/summary.json ] && log "scored $n: $(ap $n)" || log "FAIL $n (runs/ncpsi_v2/sprint/sp-${n}_*)" ) &
  sleep 2
}
ap() {   # two-pass AP@0.5 on VAL 1,2,6,10 and 1+2
  $PYL - "$1" <<'PY'
import json, sys
s = json.load(open(f"runs_team/{sys.argv[1]}/summary.json"))
print(" ".join(f"{g} {s[g]['two_pass_3_6']['all_AP50']:.3f}" for g in ("val_1_2_6_10", "team_val_1_2")))
PY
}
mkdir -p $P/runs/ncpsi_v2/sprint
