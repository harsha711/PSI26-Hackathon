#!/usr/bin/env bash
# Separate Python 3.11 env for Cellpose-DINO (dinov3 requires >= 3.11); same cellpose version as the main env.
set -e
source /ephemeral/miniforge/bin/activate
mamba create -y -q -n plant311 -c conda-forge python=3.11 numpy scipy scikit-image pandas tifffile fastremap opencv
conda activate plant311
pip install -q torch==2.6.0 torchvision --index-url https://download.pytorch.org/whl/cu124
pip install -q cellpose==4.2.1.1 git+https://github.com/facebookresearch/dinov3
python -c "import torch, cellpose, dinov3; from cellpose import models; m = models.CellposeModel(gpu=True, pretrained_model=\"cpdino\"); print(\"cpdino OK\", torch.__version__, torch.cuda.is_available())"
pip freeze | grep -iE "cellpose|dinov3|torch" > /ephemeral/psi_work/logs/plant311_versions.txt
echo PY311 READY
