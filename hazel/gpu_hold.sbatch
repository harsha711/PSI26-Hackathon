#!/bin/bash
#SBATCH --job-name=psi-hold
#SBATCH --account=nwiai_gpu
#SBATCH --partition=gpu
#SBATCH --qos=gpu
#SBATCH --no-requeue
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/runs/hold/%x_%j.out
# Holds a GPU for interactive work. The GPU type, time, CPUs and memory are chosen at submit time:
#   sbatch --gres=gpu:a30:1 --time=06:00:00 --cpus-per-task=16 --mem=64G jobs/gpu_hold.sbatch
# Run work inside it from the login node (no ssh to compute nodes):
#   srun --jobid=<JOBID> --overlap bash jobs/in_hold.sh python script.py ...
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
source $P/jobs/job_env.sh
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
# in_hold.sh waits for this marker, so steps never see a half-unpacked env.
touch "$LOCAL/.ready"
echo "holding $(hostname -s) until the time limit; scancel $SLURM_JOB_ID to release"
sleep infinity
