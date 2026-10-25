#!/bin/bash
# New inference techniques (infer_new.py) on the two checkpoints already used for Adit's inference (sprint_ms.sh):
# fr_real_e200_s1 and fr_real_e100_s2, x VAL 1, 2, 6, 10 (VAL 1 + 2 first). Workers (new_worker.sh) start inside our
# running psi-hold jobs and as sbatch jobs on every GPU type; whichever starts first takes the next task.
# usage: bash sprint_new.sh "<hold job ids>"
P=/gpfs_common/share01/nwiai/psi_hackathon
V=$P/code/ncpsi_v2
cd $V
O=$P/runs/ncpsi_v2/sprint
Q=runs_new/queue
mkdir -p $Q
mp() { $P/envs/psi/bin/python -c "import json; print(json.load(open('models/$1_trainlog.json'))['model_path'])"; }
i=0
for s in "1 2" "6 10"; do
  for t in fr_real_e200_s1 fr_real_e100_s2; do
    for n in $s; do
      i=$((i + 1)); echo "$t $(mp $t) $n" > $Q/$(printf %02d $i)_${t}_c$n.task
    done
  done
done
ls $Q
for h in $1; do
  nohup srun --jobid=$h --overlap --cpus-per-task=6 --mem=0 bash $P/jobs/in_hold.sh bash new_worker.sh \
    > $O/new_worker_hold_$h.out 2>&1 &
done
q="-p gpu_partners --qos=short_gpu --time=01:55:00 --cpus-per-task=6 --mem=64G"
for g in l40s l40s h200 h200 rtx_6000_pro rtx_6000_pro; do
  sbatch --job-name=nw-$g $q --gres=gpu:$g:1 --output=$O/new_worker_%x_%j.out hazel_job.sh bash new_worker.sh
done
sbatch --job-name=nw-a30 --time=03:00:00 --cpus-per-task=6 --mem=64G --gres=gpu:a30:1 --output=$O/new_worker_%x_%j.out \
  hazel_job.sh bash new_worker.sh
