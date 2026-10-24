#!/bin/bash
# Generic Hazel GPU job: runs whatever command you pass after the script name.
#   sbatch --gres=gpu:a30:1 hazel_job.sh python train.py --train crops/train --val crops/val --name real_only
#   sbatch --gres=gpu:h100:1 hazel_job.sh python run_cellpose.py --crops crops/val --channels 0 --diameter 0
# Pick the GPU type with --gres at submit time (the gpu partition's L40 nodes are down; a30/h100 work).
# L40S / RTX 6000 Pro exist only in gpu_partners, where nwiai_gpu is capped at 2 h:
#   sbatch -p gpu_partners --qos=short_gpu --time=01:55:00 --gres=gpu:l40s:1 hazel_job.sh python ...
# If a psi-hold job is already running, skip the queue and run inside it instead:
#   srun --jobid=<JOBID> --overlap bash /gpfs_common/share01/nwiai/psi_hackathon/jobs/in_hold.sh python ...
#
#SBATCH --account=nwiai_gpu
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=06:00:00                 # default is only 1 h
#SBATCH --requeue                       # GPU jobs can be preempted + requeued
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/runs/ncpsi/%x_%j.out

set -euo pipefail
cd "${SLURM_SUBMIT_DIR}"
# Packed env unpacked to node-local disk: imports take ~3 s instead of ~70 s from GPFS. Sets $PY.
source /gpfs_common/share01/nwiai/psi_hackathon/jobs/job_env.sh
export PY                               # for wrapped scripts like smoke.sh
nvidia-smi --query-gpu=name,memory.total --format=csv
[ "${1:-}" = python ] && { shift; set -- "$PY" "$@"; }
echo "cmd: $*"
srun "$@"
