#!/bin/bash
#SBATCH --job-name=psi_job9_test
#SBATCH --account=nwiai_gpu
#SBATCH --partition=gpu_partners
#SBATCH --qos=short_gpu
#SBATCH --gres=gpu:l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=01:55:00
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/logs/%x_%j.out
# Job 9 TEST (PSI26, samarth): scores every frozen card in psi_hackathon/final_candidates/ ONCE on TEST 5,7,8,11.
# !!! SUBMIT ONLY AFTER THE TEAM FREEZE (all cards final, job9_verify run on them, everyone agreed). !!!
# It refuses if TEST was already scored (final_test_done.json), if a card is invalid, or if a card changed since
# its VAL verify. Who/when/which cards is appended to runs/psi_samarth/v3/test_access.log before any TEST file is read.
# Resumable if preempted: re-submit; finished cards are reused and the run is closed only when all cards are done.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
source $P/jobs/job_env.sh
export MPLBACKEND=Agg
export PSI_EXP=test
export PSI_RUN_TEST=YES          # the switch: the test menu refuses without it
# export PSI_TEST_FORCE=YES      # ONLY to re-score after TEST was closed, with the whole team agreeing (logged)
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
