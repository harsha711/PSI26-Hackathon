#!/usr/bin/env bash
# Start Wallflower for a demo: build the site once, then serve site + live API on one port.
#   ./demo.sh            → http://localhost:8000   (Ctrl+C to stop)
#   VENV=/path/to/.venv ./demo.sh   if the Python environment lives elsewhere
# Every screen also works from saved runs if the model server fails (Segment, Generate, Compare, Results, Story).
set -euo pipefail
cd "$(dirname "$0")"
VENV="${VENV:-$([ -d .venv ] && echo .venv || echo ../../.venv)}"
PORT="${PORT:-8000}"

[ -d web/node_modules ] || (cd web && npm install)
(cd web && npm run build >/dev/null) && echo "site built → web/dist"

lsof -ti tcp:"$PORT" >/dev/null 2>&1 && { echo "port $PORT is busy: stop the other server first (lsof -ti tcp:$PORT | xargs kill)"; exit 1; }
echo "models: $(ls final_candidates | grep -v README | tr '\n' ' ')"
echo "open http://localhost:$PORT"
PYTORCH_ENABLE_MPS_FALLBACK=1 PYTHONPATH="$PWD" exec "$VENV/bin/uvicorn" server.app:app --port "$PORT"
