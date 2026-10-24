#!/bin/bash
# Runs one command inside a held job (gpu_hold.sbatch), reusing the env it already unpacked.
#   srun --jobid=<JOBID> --overlap bash jobs/in_hold.sh python script.py ...
# A leading "python" is swapped for the job's local-disk interpreter. Unlike job_env.sh this
# never unpacks or deletes the env: the holder job owns it.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
for _root in /scratch /dev/shm /tmp; do [ -w "$_root" ] && break; done
LOCAL="$_root/$USER/psi-$SLURM_JOB_ID"
for _ in $(seq 120); do [ -e "$LOCAL/.ready" ] && break; sleep 1; done
[ -e "$LOCAL/.ready" ] || { echo "env not ready in $LOCAL (is $SLURM_JOB_ID a psi-hold job?)" >&2; exit 1; }
export PY="$LOCAL/psi/bin/python"
export LD_LIBRARY_PATH="$LOCAL/psi/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CELLPOSE_LOCAL_MODELS_PATH="$P/cache/cellpose" PIP_CACHE_DIR="$P/cache/pip"
export MPLCONFIGDIR="$LOCAL/mpl" TMPDIR="$LOCAL/tmp" IPYTHONDIR="$LOCAL/ipython"
[ "${1:-}" = python ] && { shift; set -- "$PY" "$@"; }
exec "$@"
