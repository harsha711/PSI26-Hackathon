#!/usr/bin/env bash
# Gated difficulty probe (tmux window "probe_cal" on hack04). The probe needs ~2.5 GB RAM and ~3 GB GPU, so it must not
# overlap a 600-pair training run. Waits until a real-only arm has been running >= 8 min (loading done) with >= 4.5 GB
# available, or until the queue has finished, then runs difficulty_probe2.py; stops the probe if a synthetic arm starts.
# usage (from ~/psi_work): bash scripts/probe_gate.sh
cd ~/psi_work || exit 1
PY=~/venvs/psi/bin/python
U=$(id -u)
log() { echo "=== $(date +%F_%T) $*"; }
synth_running() { pgrep -u "$U" -f "[t]rain_arms.py.*--synth" > /dev/null; }
log "waiting: real-only arm >= 8 min in and MemAvailable >= 4500 MB (or the queue finished)"
while true; do
  avail=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
  pid=$(pgrep -u "$U" -f "[t]rain_arms.py --name real_only" | head -1)
  if [ -n "$pid" ] && [ "$(ps -o etimes= -p "$pid" | tr -d ' ')" -ge 480 ] && [ "$avail" -ge 4500 ] && ! synth_running; then
    log "window open: real-only pid $pid, MemAvailable $avail MB"; break
  fi
  if ! pgrep -u "$U" -f "[r]un_chain.sh" > /dev/null && ! pgrep -u "$U" -f "[t]rain_arms.py" > /dev/null && [ "$avail" -ge 4500 ]; then
    log "queue finished, MemAvailable $avail MB"; break
  fi
  sleep 60
done
CUDA_VISIBLE_DEVICES=0 nice -n 10 $PY -I scripts/difficulty_probe2.py --channels polyt+dapi,polyt,dapi \
  --sets data/synth_v2b_tissue,data/synth_v2b_sections,data/synth_cal_tissue,data/synth_cal_sections,data/synth_v3_tissue,data/synth_v3_sections,data/synth_gen_tissue,data/synth_gen_sections \
  --n 40 --out runs/difficulty_probe_cal.json 2>&1 | grep --line-buffered -v -E "INFO|UserWarning|sparse_coo_tensor" &
sleep 2
probe=$(pgrep -u "$U" -f "[d]ifficulty_probe2.py" | head -1)
while [ -n "$probe" ] && kill -0 "$probe" 2> /dev/null; do
  if synth_running; then log "synthetic arm started: stopping the probe (partial results kept)"; kill "$probe"; fi
  sleep 15
done
wait
log "probe finished; results in runs/difficulty_probe_cal.json"
