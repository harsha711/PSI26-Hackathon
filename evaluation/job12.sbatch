#!/bin/bash
#SBATCH --job-name=psi_job12_overlays
#SBATCH --account=nwiai_gpu
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=00:45:00
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/logs/%x_%j.out
# Job 12 (PSI26, samarth): outline pictures + per-cell classes from job 9 verify's saved VAL predictions. No Cellpose,
# no training (~10 min). Output: runs/psi_samarth/v3/overlays/ → download that folder. Re-submit after TEST closes for TEST.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
source $P/jobs/job_env.sh
export MPLBACKEND=Agg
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
$PY -u $CODE/hazel/job12.py
