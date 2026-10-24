#!/usr/bin/env bash
# [WSL] Start JupyterLab on a Hazel GPU you pick, and relay it to http://localhost:$LOCAL_PORT.
#   bash notebook.sh                 interactive: shows free GPUs now, asks which one, hours, CPUs, memory
#   bash notebook.sh a100 gpu 4      non-interactive: GPU type, partition, hours
#   bash notebook.sh attach [JOBID]  re-open the relay to a notebook job that is already running
# Needs the warm `hazel` ssh master (ssh hazel once: VPN + password + Duo).
# Route: laptop localhost -> one `ssh hazel srun --jobid=<id> --overlap` step running psi_relay.py
# on the job's node (no ssh to compute nodes, nothing listens on the login node).
# Ctrl+C closes the relay and asks whether to cancel the job (frees the GPU for others).
# Everything it creates on Hazel stays under /gpfs_common/share01/nwiai/psi_hackathon.
set -euo pipefail
P=/gpfs_common/share01/nwiai/psi_hackathon
D=$P/runs/notebook
LOCAL_PORT="${LOCAL_PORT:-8890}" CPUS="${CPUS:-}" MEM="${MEM:-}"
HERE="$(cd "$(dirname "$0")" && pwd)"
S=(ssh -o BatchMode=yes -o ConnectTimeout=20 hazel)
ssh -O check hazel >/dev/null 2>&1 || { echo "The hazel link is cold: run 'ssh hazel' (VPN + password + Duo), then retry." >&2; exit 1; }

# GPU memory (GB) per card type.
declare -A MEMGB=([rtx_2080]=8 [a30]=24 [a10]=24 [l40]=48 [l40s]=48 [a100]=80 [h100]=80 [h200]=141 [rtx_6000_pro]=96)
declare -A QOS=([gpu]=gpu [gpu_partners]=short_gpu)
declare -A MAXH=([gpu]=72 [gpu_partners]=2)

free_gpus () {  # prints: partition type free total   (P100/GTX 1080 left out: too old for this torch build)
  "${S[@]}" 'python3 - <<"PY"
import subprocess, re, collections
out = subprocess.run(["sinfo", "-h", "-N", "-p", "gpu,gpu_partners", "-O",
                      "Partition:20,NodeList:12,Gres:60,GresUsed:80,StateLong:20"],
                     capture_output=True, text=True).stdout
tot, free = collections.Counter(), collections.Counter()
seen = set()
for line in out.splitlines():
    part, node, gres, used, state = line.split()[:5]
    if (part, node) in seen or any(s in state for s in ("down", "drain", "maint", "fail", "reserved")):
        continue
    seen.add((part, node))
    g = re.search(r"gpu:([\w]+):(\d+)", gres)
    if not g: continue
    typ, n = g.group(1), int(g.group(2))
    u = re.search(r"gpu:[\w]+:(\d+)", used)
    tot[part, typ] += n; free[part, typ] += n - (int(u.group(1)) if u else 0)
for (part, typ), n in sorted(tot.items()):
    if typ in ("p100", "gtx_1080"): continue
    print(part, typ, free[part, typ], n)
PY'
}

attach () {
  local job="$1"
  echo "job $job: waiting for it to start and for Jupyter to come up..."
  local info=""
  for _ in $(seq 1 240); do
    local st; st=$("${S[@]}" "squeue -j $job -h -o %T" 2>/dev/null || true)
    [ -z "$st" ] && { echo "job $job is not in the queue any more; log: $D/psi-notebook_$job.out" >&2; exit 1; }
    [ "$st" = PENDING ] && { printf "\r  queued (%s)   " "$("${S[@]}" "squeue -j $job -h -o %r")"; sleep 15; continue; }
    info=$("${S[@]}" "cat $D/info-$job.json 2>/dev/null" || true)
    [ -n "$info" ] && break
    printf "\r  running, unpacking env / starting Jupyter...   "; sleep 5
  done
  echo
  [ -n "$info" ] || { echo "Jupyter did not start in time; log: $D/psi-notebook_$job.out" >&2; exit 1; }
  local port node gpu token
  port=$(printf '%s' "$info" | python3 -c "import json,sys; print(json.load(sys.stdin)['port'])")
  node=$(printf '%s' "$info" | python3 -c "import json,sys; print(json.load(sys.stdin)['node'])")
  gpu=$(printf '%s' "$info" | python3 -c "import json,sys; print(json.load(sys.stdin)['gpu'])")
  token=$("${S[@]}" "cat $D/token-$job")
  # The node runs the copy uploaded here (one per user), so both relay ends speak the same protocol.
  local relay="$D/relay-\$USER.py"
  "${S[@]}" "cat > $relay" < "$HERE/psi_relay.py"
  python3 "$HERE/psi_relay.py" laptop --map "$LOCAL_PORT:$port" -- \
    ssh -o BatchMode=yes -o ServerAliveInterval=30 -e none hazel \
    "srun --jobid=$job --overlap --unbuffered --ntasks=1 python3 -u $relay node --allow $port" &
  RELAY_PID=$!
  trap "kill $RELAY_PID 2>/dev/null; on_exit $job" EXIT
  for _ in $(seq 1 60); do
    code=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$LOCAL_PORT/api/status?token=$token" || true)
    [ "$code" = 200 ] && break
    kill -0 "$RELAY_PID" 2>/dev/null || { echo "relay into job $job failed" >&2; exit 1; }
    sleep 1
  done
  [ "$code" = 200 ] || { echo "Jupyter is not answering through the relay (http $code)" >&2; exit 1; }
  cat <<MSG

  Jupyter on $node ($gpu), job $job
  Browser:  http://localhost:$LOCAL_PORT/lab?token=$token
  VS Code:  open a .ipynb -> Select Kernel -> Existing Jupyter Server -> paste
            http://localhost:$LOCAL_PORT/?token=$token
            then pick "Python 3 (ipykernel)" (the job's env, on fast local disk)
  Files:    the server's root is $P

  Keep this window open. Ctrl+C closes the relay (and asks about the job).
  Re-attach later:  bash notebook.sh attach $job

MSG
  wait "$RELAY_PID" || true
}

on_exit () {
  local job="$1"
  echo
  if [ -t 0 ]; then
    read -r -p "Cancel job $job too (frees the GPU)? [Y/n] " a || a=y
    case "${a:-y}" in [nN]*) echo "job $job keeps running until its time limit; re-attach: bash notebook.sh attach $job";;
                      *) "${S[@]}" "scancel $job" && echo "job $job cancelled";; esac
  else
    echo "job $job is still running; scancel $job when done"
  fi
}

if [ "${1:-}" = attach ]; then
  JOB="${2:-$("${S[@]}" "squeue -u \$USER -n psi-notebook -h -t R,PD -o %i | head -1")}"
  [ -n "$JOB" ] || { echo "no psi-notebook job running" >&2; exit 1; }
  attach "$JOB"; exit
fi

mapfile -t ROWS < <(free_gpus)
[ "${#ROWS[@]}" -gt 0 ] || { echo "could not read GPU availability" >&2; exit 1; }

if [ $# -ge 2 ]; then
  TYPE="$1" PART="$2" HOURS="${3:-2}"
else
  echo
  echo "GPUs on Hazel right now (account nwiai_gpu):"
  printf "  %-3s %-13s %-6s %-14s %-9s %s\n" "#" "GPU" "mem" "partition" "max time" "free/total"
  i=0
  for r in "${ROWS[@]}"; do
    read -r part typ fr tot <<<"$r"; i=$((i+1))
    printf "  %-3s %-13s %-6s %-14s %-9s %s\n" "$i" "$typ" "${MEMGB[$typ]:-?}GB" "$part" "${MAXH[$part]}h" "$fr/$tot"
  done
  echo "  (free = 0 means the job waits in the queue until one frees up)"
  read -r -p "Pick a GPU [1-$i]: " pick
  [[ "$pick" =~ ^[0-9]+$ ]] && [ "$pick" -ge 1 ] && [ "$pick" -le "$i" ] || { echo "invalid choice" >&2; exit 1; }
  read -r part typ fr tot <<<"${ROWS[$((pick-1))]}"
  TYPE=$typ PART=$part
  read -r -p "Hours (max ${MAXH[$PART]}) [2]: " HOURS; HOURS=${HOURS:-2}
  [ -n "$CPUS" ] || { read -r -p "CPUs [8]: " CPUS; CPUS=${CPUS:-8}; }
  [ -n "$MEM" ]  || { read -r -p "RAM GB [64]: " MEM; MEM=${MEM:-64}; }
fi
CPUS=${CPUS:-8} MEM=${MEM:-64}
[ -n "${QOS[$PART]:-}" ] || { echo "unknown partition $PART (use gpu or gpu_partners)" >&2; exit 1; }
[ "$HOURS" -le "${MAXH[$PART]}" ] 2>/dev/null || { echo "$PART allows at most ${MAXH[$PART]} h" >&2; exit 1; }

"${S[@]}" "mkdir -p $D"
JOB=$("${S[@]}" "cd $P && sbatch --parsable --partition=$PART --qos=${QOS[$PART]} --gres=gpu:$TYPE:1 \
  --time=$HOURS:00:00 --cpus-per-task=$CPUS --mem=${MEM}G jobs/notebook.sbatch")
echo "submitted job $JOB: 1x $TYPE on $PART for ${HOURS}h, $CPUS CPUs, ${MEM} GB RAM"
attach "$JOB"
