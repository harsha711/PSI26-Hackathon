#!/bin/bash
# Longest runs, only possible without the 2 h gpu_partners limit: real-only 500 ep, seeds 0 and 1, on the
# 18-crop recipe (same settings as final.sh), both inside the H100 hold once it starts; then team_eval in
# the hold. Waits up to 8 h for the hold. Log: runs/ncpsi_v2/final_h100.log. TEST untouched.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
D=$P/data/hackathon-data
cd $V
export TMPDIR=$P/tmp MPLCONFIGDIR=$P/tmp/mpl PSI_CALLUS_ROOT=$D/callus PSI_EVAL_CACHE=$V/cache_evalkit
PY=$P/envs/psi/bin/python
H=1536616
log() { echo "$(date '+%F %T') $*"; }
ck() { $PY -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }
inh() { srun --jobid=$H --overlap bash $P/jobs/in_hold.sh "$@"; }

end=$(( $(date +%s) + 8 * 3600 ))
until [ "$(squeue -h -j $H -o %T)" = RUNNING ]; do
  [ -z "$(squeue -h -j $H -o %T)" ] && { log "H100 hold $H gone without starting"; exit 1; }
  [ $(date +%s) -gt $end ] && { log "H100 hold did not start within 8 h"; exit 1; }
  sleep 120
done
log "H100 hold $H running on $(squeue -h -j $H -o %N); real-only 500 ep x 2 seeds"
for s in 0 1; do
  n=fr_real_e500_s$s
  ( [ -s models/${n}_trainlog.json ] || inh python train.py --train crops_callus_ds3/train --val crops_callus_ds3/val \
        --channels 0,1 --nimg-per-epoch 100 --init cpsam --save-dir models --save-every 50 --epochs 500 --seed $s \
        --name $n > $P/runs/ncpsi_v2/tr-$n.log 2>&1
    m=$(ck $n) || { log "FAIL training $n"; exit 1; }
    inh python team_eval.py --model "$m" --channels dapi+polyt --tag $n --samples 1,2,6,10 --factors 2,3,6 --out runs_team \
      > $P/runs/ncpsi_v2/te-$n.log 2>&1
    log "scored $n: $(tail -n 1 $P/runs/ncpsi_v2/te-$n.log)" ) &
done
wait
$PY rank_val.py --group val_1_2_6_10 | tee runs_team/final_rank_val_1_2_6_10.md
log "final_h100 done"
