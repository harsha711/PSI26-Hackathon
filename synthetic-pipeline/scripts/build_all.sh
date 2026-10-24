#!/usr/bin/env bash
# CPU chain: every dataset the experiment queue needs, in the order it needs them.
cd /ephemeral/work
PY="/ephemeral/miniforge/envs/plant/bin/python -W ignore"
while pgrep -f "build_dataset.py synth_calibrated" >/dev/null; do sleep 20; done
$PY scripts/build_dataset.py synth_tx --kind synth --params calibrated --tx --n 1500
$PY scripts/build_dataset.py real_train_tx --kind real --tx
$PY scripts/build_dataset.py synth_prior --kind synth --params prior --n 1500
$PY scripts/build_dataset.py naive --kind naive --n 1500
for a in no_optics no_nuclei no_artifacts no_vacuoles; do
  $PY scripts/build_dataset.py abl_$a --kind synth --params calibrated --ablate $a --n 1500
done
echo "ALL DATASETS BUILT"
