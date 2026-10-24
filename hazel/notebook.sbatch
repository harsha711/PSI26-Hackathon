#!/bin/bash
#SBATCH --job-name=psi-notebook
#SBATCH --account=nwiai_gpu
#SBATCH --no-requeue
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/runs/notebook/%x_%j.out
# JupyterLab inside a GPU job. Submitted by notebook.sh, which passes the GPU type, partition,
# QOS, time, CPUs and memory you chose. Jupyter listens on the node's loopback only and needs
# a per-job token; notebook.sh reaches it through `srun --overlap` (no ssh to compute nodes).
# --no-requeue: if the job is preempted it ends instead of silently restarting.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
D=$P/runs/notebook
source $P/jobs/job_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
PORT=$($PY -c "import socket; s=socket.socket(); s.bind(('127.0.0.1',0)); print(s.getsockname()[1])")
TOKEN=$($PY -c "import secrets; print(secrets.token_hex(24))")
( umask 077; : > "$D/token-$SLURM_JOB_ID" )
# runs/notebook has inherited ACLs for teammates; strip them so only the job owner can read the token.
setfacl -b "$D/token-$SLURM_JOB_ID" 2>/dev/null || true
chmod 600 "$D/token-$SLURM_JOB_ID"
printf '%s' "$TOKEN" > "$D/token-$SLURM_JOB_ID"
# The job's own env is the default kernel ("Python 3 (ipykernel)"), running from local disk.
printf '{"port": %s, "node": "%s", "gpu": "%s"}\n' "$PORT" "$(hostname -s)" \
  "$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)" > "$D/info-$SLURM_JOB_ID.json"
trap 'rm -f "$D/token-$SLURM_JOB_ID" "$D/info-$SLURM_JOB_ID.json"; rm -rf "$LOCAL"' EXIT
cd $P
$PY -m jupyter lab --no-browser --ip=127.0.0.1 --port="$PORT" \
  --IdentityProvider.token="$TOKEN" --ServerApp.root_dir="$P" \
  --ServerApp.allow_remote_access=False --ServerApp.terminado_settings='{"shell_command":["/bin/bash"]}'
