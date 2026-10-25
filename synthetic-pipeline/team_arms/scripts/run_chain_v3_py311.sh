#!/usr/bin/env bash
# v3 (Python 3.11 env for cpdino): calls train_arms_v3.py. Run training arms one after another on the GPU. Each non-comment line of ARMS_FILE holds the
# arguments for one train_arms.py run, e.g.
#   --name real_only --real-dev 9,3,4 --epochs 40 --nimg-per-epoch 100
# usage (on the VM): cd ~/psi_work && nohup bash scripts/run_chain.sh arms.txt > runs/chain.log 2>&1 &
set -u
cd ~/psi_work
mkdir -p runs
while IFS= read -r line <&3; do
  [[ -z "${line// }" || "$line" == \#* ]] && continue
  echo "=== $(date +%F_%T) START $line"
  # shellcheck disable=SC2086
  nice -n 5 /ephemeral/miniforge/envs/plant311/bin/python -I scripts/train_arms_v3.py $line
  rc=$?
  echo "=== $(date +%F_%T) END exit=$rc"
done 3< "$1"
