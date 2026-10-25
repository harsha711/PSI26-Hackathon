#!/bin/bash
# Takes over from best.sh after its step 2a (2026-10-24 ~14:20). best.sh's driver was stopped so the
# two-stage seeds could start at once as their own jobs instead of waiting for the 60-epoch seeds;
# the jobs it had already submitted kept running. Adds real-only 30 ep seeds 1-2 and 100 ep seeds 0-2
# (30 vs 60 vs 100 epochs, same team recipe).
#   Input  runs/ncpsi_v2/best2_jobs.txt: "<model name> <slurm job id>" per training job
#   Each model is scored with the team evalkit as soon as its training job ends; then tables + seed
#   means, and "best done" (dino.sh step D waits for it). VAL only.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
D=$P/data/hackathon-data
cd $V
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl PSI_CALLUS_ROOT=$D/callus PSI_EVAL_CACHE=$V/cache_evalkit
PY=$P/envs/psi/bin/python
log() { echo "$(date '+%F %T') $*"; }
gpuj() { local n=$1; shift; sbatch --wait --job-name=$n -p gpu_partners --qos=short_gpu --gres=gpu:l40s:1 --time=01:55:00 \
          --cpus-per-task=8 --mem=64G --output=$P/runs/ncpsi_v2/${n}_%j.out hazel_job.sh "$@"; }
ck() { $PY -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }
TE="--samples 1,2,6,10 --factors 2,3,6 --out runs_team"
gone() { [ -z "$(squeue -h -j $1 -o %T 2>/dev/null)" ]; }

score() {   # name [training job id | "file": trained inside the hold by ts_hold.sh]
  local n=$1 j=${2:-} m t
  if [ "$j" = file ]; then
    until [ -e models/${n}_trainlog.json ] || [ -e $P/runs/ncpsi_v2/$n.failed ]; do sleep 60; done
  elif [ -n "$j" ]; then
    until gone $j; do sleep 60; done
  fi
  t=$(squeue -h -u $USER -n te-$n -o %i | head -1)   # restarted driver: don't score twice
  if [ -n "$t" ]; then log "$n: already being scored (job $t)"; until gone $t; do sleep 60; done; return; fi
  [ -s runs_team/$n/summary.json ] && { log "$n: already scored"; return; }
  m=$(ck $n) || { log "FAIL no model $n (job $j)"; return; }
  log "scoring $n"
  gpuj te-$n python team_eval.py --model "$m" --channels dapi+polyt --tag $n $TE > /dev/null
  log "scored $n"
}

log "best2: scoring the 2a models + the jobs in best2_jobs.txt as they finish"
for n in ts_pretrain_mesh ts_real_e30_s0; do score $n & done
while read n j; do [ -n "$n" ] && score $n $j & done < $P/runs/ncpsi_v2/best2_jobs.txt
wait

log "results"
$PY - <<'PY'
import json, glob, statistics as st
rows = []
for f in sorted(glob.glob("runs_team/*/summary.json")):
    s = json.load(open(f))
    for g in ("team_val_1_2", "val_1_2_6_10"):
        for mode, v in s.get(g, {}).items():
            rows.append((s["tag"], g, mode, v["all_AP50"], v["all_AP75"], v["small_recall50"], v["medium_recall50"], v["large_recall50"]))
print(f"{'tag':26s} {'group':13s} {'mode':13s} AP50   AP75   rec S/M/L")
for r in rows:
    print(f"{r[0]:26s} {r[1]:13s} {r[2]:13s} {r[3]:.3f}  {r[4]:.3f}  {r[5]:.2f}/{r[6]:.2f}/{r[7]:.2f}")
print("\nseed means (AP50, mean +- sd over seeds)")
for fam in ("ts_real_e30_s", "ts_real_e60_s", "ts_real_e100_s", "ts_two_stage_s", "ts1_real_e60_s", "ts1_two_stage_s"):
    for g in ("team_val_1_2", "val_1_2_6_10"):
        for mode in ("f3", "two_pass_3_6", "ms_2_3"):
            v = [r[3] for r in rows if r[0].startswith(fam) and r[1] == g and r[2] == mode]
            if len(v) >= 2:
                print(f"  {fam:16s} {g:13s} {mode:13s} {st.mean(v):.3f} +- {st.stdev(v):.3f}  ({', '.join(f'{x:.3f}' for x in v)})")
PY
log "best done"
