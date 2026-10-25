#!/bin/bash
# GPU worker for infer_new.py (user, 2026-10-25 02:45: "use whatever GPUs you find available"). Started on every GPU
# type at once (sbatch hazel_job.sh bash new_worker.sh, or inside a psi-hold via in_hold.sh); whichever starts claims the
# next task in runs_new/queue (one "tag checkpoint sample" per file, atomic mkdir lock) and loops until none are left.
# Takes no new task when < 15 min remain on its allocation. A failed task drops its lock so another worker retries it.
P=/gpfs_common/share01/nwiai/psi_hackathon
cd $P/code/ncpsi_v2
export PSI_CALLUS_ROOT=$P/data/hackathon-data/callus PSI_EVAL_CACHE=$P/code/ncpsi_v2/cache_evalkit
PY=${PY:-$P/envs/psi/bin/python}
Q=runs_new/queue
end=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null || echo $(( $(date +%s) + 6000 )))
for t in $Q/*.task; do
  n=$(basename $t .task)
  [ $(( end - $(date +%s) )) -lt 900 ] && { echo "$(date +%T) < 15 min left, stopping"; break; }
  mkdir $Q/$n.lock 2>/dev/null || continue
  read tag model sample < $t
  [ -s runs_new/$tag/rows_callus_$sample.jsonl ] && continue
  echo "$(date +%T) $(hostname) job $SLURM_JOB_ID: $n"
  $PY infer_new.py --model $model --tag $tag --samples $sample --out runs_new || { echo "FAIL $n"; rmdir $Q/$n.lock; }
done
echo "$(date +%T) worker done"
