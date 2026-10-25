#!/bin/bash
# Login-node driver, meant to run inside tmux: freeze split -> callus crops (CPU) -> smoke test (GPU).
#   tmux new -s psi-run "bash pipeline.sh"
# Every step is its own Slurm job/step, so losing the ssh connection loses nothing.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
K=$P/code/ncpsi_eval
C=crops_callus_ds2
cd $K
export TMPDIR=$P/tmp
log() { echo "$(date '+%F %T') $*"; }

# split.json is created once from the approved proposal and never overwritten.
[ -e split.json ] || cp split.proposed.json split.json

log "make_crops: callus, dapi+polyt, 3072 px native, downsample 2 -> $C"
sbatch --wait --account=nwiai_cpu --partition=compute --qos=normal --job-name=psi-crops -c 2 --mem=24G \
  --time=03:00:00 --output=$P/runs/ncpsi/crops_%j.out \
  --wrap="$P/envs/psi/bin/python -u make_crops.py --root $P/data/hackathon-data --split split.json \
          --organs callus --stains dapi,polyt --size 3072 --downsample 2 --out $C" \
  || { log "make_crops FAILED (see runs/ncpsi/crops_*.out)"; exit 1; }
log "crops: $(ls $C/train/*_img.tif | wc -l) train, $(ls $C/val/*_img.tif | wc -l) val, $(ls $C/test/*_img.tif | wc -l) test"

H=$(cat $P/runs/hold/CURRENT 2>/dev/null)
if [ -n "$H" ] && [ "$(squeue -h -j "$H" -o %T 2>/dev/null)" = RUNNING ]; then
  log "smoke test inside held job $H"
  srun --jobid="$H" --overlap bash $P/jobs/in_hold.sh bash $K/smoke.sh $C 2>&1 | tee $P/runs/ncpsi/smoke_hold_$H.out
else
  log "hold not running yet -> smoke test on an L40S (gpu_partners, 1 h)"
  sbatch --wait --job-name=psi-smoke -p gpu_partners --qos=short_gpu --gres=gpu:l40s:1 --time=01:00:00 \
    hazel_job.sh bash $K/smoke.sh $C
  tail -n 40 $P/runs/ncpsi/psi-smoke_*.out
fi
log "pipeline done"
