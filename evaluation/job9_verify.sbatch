#!/bin/bash
#SBATCH --job-name=psi_job9_verify
#SBATCH --account=nwiai_gpu
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:55:00
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/logs/%x_%j.out
# Job 9 verify (PSI26, samarth): runs every card in psi_hackathon/final_candidates/ on VAL 1,2 (plus our internal ladder) and prints strict-metric CIs. VAL only, no training, never opens TEST. Creates the stock + samarth_v2 cards if missing.
# Resumable: re-submit to continue (scores are reused while a card is unchanged). ~30-45 min with the two default cards.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
source $P/jobs/job_env.sh
export MPLBACKEND=Agg
export PSI_EXP=verify
export PSI_DATA=$P/data/hackathon-data
export PSI_OUT=$P/runs/psi_samarth
export PSI_MESH_CACHE=$PSI_OUT/meshes

CODE=$TMPDIR/psi_code
SRC=${SLURM_SUBMIT_DIR:-$P/code/psi_samarth}
[ -f $SRC/psi_code.zip ] || SRC=$P/code/psi_samarth
$PY -m zipfile -e $SRC/psi_code.zip $CODE
export PYTHONPATH=$CODE
if ! $PY -c "import skimage, trimesh, shapely, matplotlib" 2>/dev/null; then
  $PY -m pip install -q --target $TMPDIR/extra scikit-image trimesh shapely matplotlib
  export PYTHONPATH=$CODE:$TMPDIR/extra
fi

hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
$PY -u $CODE/hazel/job9.py
