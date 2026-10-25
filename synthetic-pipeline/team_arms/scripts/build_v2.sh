#!/usr/bin/env bash
# CPU chain for phase B/C/E data: v2 synthetic sets (callus2 preset, maskbank_v2) and GAN-refined copies.
cd /ephemeral/work; PY="nice -n 5 /ephemeral/miniforge/envs/plant/bin/python -W ignore"
while pgrep -f "make_mask_bank.py --set v2" >/dev/null; do sleep 30; done
$PY scripts/build_dataset.py ours_v2_sections --kind synth --params calibrated --format harsha --preset callus2 \
  --bank /ephemeral/work/maskbank_v2 --bank_frac 1.0 --n 5000 --out_root /ephemeral/psi_work/data
$PY scripts/build_dataset.py ours_v2_sections_tx --kind synth --params calibrated --format harsha --preset callus2 --tx \
  --bank /ephemeral/work/maskbank_v2 --bank_frac 1.0 --n 3000 --out_root /ephemeral/psi_work/data
until [ -f refiner/G.pt ]; do sleep 30; done
$PY scripts/train_refiner.py apply --src /ephemeral/psi_work/data/ours_v2_sections --dst /ephemeral/psi_work/data/refined_v2_sections
echo "BUILD V2 DONE $(date +%T)"
