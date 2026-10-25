#!/bin/bash
# Like new_worker.sh, for any queue/script: bash new_worker2.sh <queue dir> <script.py> <rows prefix>
# Task file: "tag checkpoint sample". Done when runs_new/<tag>/<rows prefix>callus_<sample>.jsonl exists. A task whose
# input (runs_new/<tag>/labels_callus_<sample>.npz) is not there yet is skipped (left for a later pass).
P=/gpfs_common/share01/nwiai/psi_hackathon
cd $P/code/ncpsi_v2
export PSI_CALLUS_ROOT=$P/data/hackathon-data/callus PSI_EVAL_CACHE=$P/code/ncpsi_v2/cache_evalkit
PY=${PY:-$P/envs/psi/bin/python}
Q=$1; SCRIPT=$2; PFX=$3
end=$(date -d "$(squeue -h -j $SLURM_JOB_ID -o %e)" +%s 2>/dev/null || echo $(( $(date +%s) + 6000 )))
for pass in 1 2 3 4 5 6 7 8 9 10 11 12; do
  left=0
  for t in $Q/*.task; do
    n=$(basename $t .task)
    [ $(( end - $(date +%s) )) -lt 900 ] && { echo "$(date +%T) < 15 min left, stopping"; exit 0; }
    read tag model sample < $t
    [ -s runs_new/$tag/${PFX}callus_$sample.jsonl ] && continue
    [ -e $Q/$n.lock ] && continue
    [ "$SCRIPT" != infer_new.py ] && [ ! -s runs_new/$tag/labels_callus_$sample.npz ] && { left=1; continue; }
    mkdir $Q/$n.lock 2>/dev/null || continue
    echo "$(date +%T) $(hostname) job $SLURM_JOB_ID: $SCRIPT $n"
    $PY $SCRIPT --model $model --tag $tag --samples $sample --out runs_new || { echo "FAIL $n"; rmdir $Q/$n.lock; }
  done
  [ $left = 0 ] && break
  sleep 120
done
echo "$(date +%T) worker done"
