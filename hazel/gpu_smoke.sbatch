#!/bin/bash
#SBATCH --job-name=psi_gpu_smoke
#SBATCH --account=nwiai_gpu
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=/gpfs_common/share01/nwiai/psi_hackathon/logs/%x_%j.out
# Smoke test with the packed env. Pick the GPU at submit time, e.g.
#   sbatch --partition=gpu_partners --qos=short_gpu --gres=gpu:a100:1 jobs/gpu_smoke.sbatch
#   sbatch --partition=gpu          --qos=gpu       --gres=gpu:l40:1  jobs/gpu_smoke.sbatch
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
source $P/jobs/job_env.sh
export MPLBACKEND=Agg
hostname; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
T0=$(date +%s)
$PY - <<'PY'
import time, numpy as np, tifffile, torch
t=time.time()
from cellpose import models
import skimage, trimesh, shapely, matplotlib, pandas
print("imports", round(time.time()-t,1), "s | torch", torch.__version__, "cuda", torch.cuda.is_available(), torch.cuda.get_device_name(0))
P="/gpfs_common/share01/nwiai/psi_hackathon/data/hackathon-data/_tutorial"
t=time.time(); polyt=tifffile.imread(f"{P}/images/tutorial_polyt.tif"); print("load 12k image", round(time.time()-t,1), "s", polyt.shape)
crop=polyt[5000:7048,5000:7048].astype(np.float32)
m=models.CellposeModel(gpu=True)
t=time.time(); masks,_,_=m.eval(crop, diameter=None); print("cellpose 2048^2 crop", round(time.time()-t,1), "s ->", masks.max(), "cells")
print("peak GPU mem", round(torch.cuda.max_memory_allocated()/2**30,2), "GiB")
PY
echo "total $(( $(date +%s)-T0 )) s"; echo SMOKE_DONE
