#!/usr/bin/env bash
# run_chain.sh plus a GPU gate (Brev, Sat Oct 24 ~2:35 pm). Before each run, wait until fewer than MAX_RUNS train_arms.py
# processes are running AND the GPU has at least MIN_FREE_MB free, on two checks 60 s apart. At 2:24 pm a fifth training
# job outside the lanes filled the A100 and three queued runs died with CUDA out-of-memory errors; this lane yields
# instead. (Free memory alone is not enough: a run that is still loading data holds little GPU memory yet.)
# usage (from ~/psi_work): MAX_RUNS=4 MIN_FREE_MB=12000 bash scripts/run_chain_gpuwait.sh scripts/arms_brev_d2.txt
set -u
cd ~/psi_work
mkdir -p runs
MIN_FREE_MB=${MIN_FREE_MB:-12000}
MAX_RUNS=${MAX_RUNS:-4}
free_mb() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
n_runs() { pgrep -c -f "^[^ ]*/python[0-9.]* -I scripts/train_arms[.]py"; }   # the python process only, not sh -c wrappers
room() { [ "$(n_runs)" -lt "$MAX_RUNS" ] && [ "$(free_mb)" -ge "$MIN_FREE_MB" ]; }
while IFS= read -r line <&3; do
  [[ -z "${line// }" || "$line" == \#* ]] && continue
  n=0
  until room && sleep 60 && room; do
    (( n++ % 10 == 0 )) && echo "=== $(date +%F_%T) waiting: $(n_runs) training runs (max $MAX_RUNS), $(free_mb) MB free (need $MIN_FREE_MB)"
    sleep 60
  done
  echo "=== $(date +%F_%T) START $line"
  # shellcheck disable=SC2086
  nice -n 5 ~/venvs/psi/bin/python -I scripts/train_arms.py $line
  rc=$?
  echo "=== $(date +%F_%T) END exit=$rc"
done 3< "$1"
