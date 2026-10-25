#!/usr/bin/env bash
# One-time setup of a Brev GPU instance as a second training lane (Sat Oct 24, instance rolling-emerald-constrictor, A100).
# Creates ~/venvs/psi with the VM's key package versions (Cellpose 4.2.1.1, torch 2.11 cu128) and ~/psi_work/{scripts,cache,
# data,runs,logs}, so run_chain.sh and train_arms.py run unchanged. Data is copied separately from the laptop (scp -3 from
# hack04): the real 3x caches of samples 9, 3, 4, 6, 10 and validation 1, 2 only, never test (allowed on Brev per Harsha,
# 10:33 am). usage (on the instance): bash brev_setup.sh 2>&1 | tee ~/brev_setup.log
set -euo pipefail
nvidia-smi --query-gpu=name,memory.total --format=csv
python3 -V || true
free -g | head -2
df -h ~ | tail -1
mkdir -p ~/psi_work/scripts ~/psi_work/cache ~/psi_work/data ~/psi_work/runs ~/psi_work/logs ~/venvs
export PATH="$HOME/.local/bin:$PATH"
if ! command -v uv > /dev/null; then
  python3 -m pip install --user --quiet uv 2> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
fi
uv venv --python 3.12 ~/venvs/psi
uv pip install --python ~/venvs/psi/bin/python torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
uv pip install --python ~/venvs/psi/bin/python cellpose==4.2.1.1 fastremap tifffile imagecodecs scikit-image scipy pandas \
  opencv-python-headless natsort roifile matplotlib
~/venvs/psi/bin/python -I -c "import torch, cellpose, cv2; from cellpose import version; print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0)); print('cellpose', version)"
echo SETUP_OK
