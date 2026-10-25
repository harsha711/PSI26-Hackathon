#!/bin/bash
# Two-stage real fine-tune (mesh-pretrained cpsam_v2 -> real 30 ep) x 3 seeds, inside the held L40S so they
# start at once (2026-10-24 14:25: the A100 node refused our account; other GPU types were hours out).
# Checkpoint every 5 epochs. A failed run leaves runs/ncpsi_v2/<name>.failed; best2.sh scores the rest.
set -uo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
cd $V
export TMPDIR=$P/tmp
H=$(cat $P/runs/hold/CURRENT)
[ "$(squeue -h -j $H -o %T)" = RUNNING ] || { echo "hold $H is not running"; exit 1; }
PRE=$($P/envs/psi/bin/python -c "import json; print(json.load(open('models/ts_pretrain_mesh_trainlog.json'))['model_path'])")
echo "$(date '+%F %T') hold $H, init $PRE"
for s in 0 1 2; do
  ( srun --jobid=$H --overlap bash $P/jobs/in_hold.sh python train.py --train crops_team_ds3/train --val crops_team_ds3/val \
      --channels 0,1 --nimg-per-epoch 100 --save-dir models --save-every 5 --init $PRE --epochs 30 --seed $s \
      --name ts_two_stage_s$s > $P/runs/ncpsi_v2/tr-two_stage_s${s}_hold.log 2>&1 \
    || touch $P/runs/ncpsi_v2/ts_two_stage_s$s.failed
    echo "$(date '+%F %T') ts_two_stage_s$s: $(tail -n 1 $P/runs/ncpsi_v2/tr-two_stage_s${s}_hold.log)" ) &
done
wait
echo "$(date '+%F %T') ts_hold done"
