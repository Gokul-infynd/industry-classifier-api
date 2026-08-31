#!/bin/bash
# Starts BOTH services under PM2:
#   industry-classifier-api    -- the classification API (port 2000)
#   industry-classifier-admin  -- the Streamlit admin panel (port 8501)
# Kills anything already bound to the target ports first (a crashed/orphaned
# prior run, a manual `uvicorn`/`streamlit` invocation, etc.) so this is
# always safe to re-run, then replaces any existing PM2-managed instances
# rather than spawning duplicates under new ids.
set -e
cd "$(dirname "$0")"

APP_NAME="industry-classifier-api"
ADMIN_NAME="industry-classifier-admin"
PORT="${APP_PORT:-2000}"
ADMIN_PORT="${ADMIN_PORT:-8501}"

for name in "$APP_NAME" "$ADMIN_NAME"; do
  pm2 delete "$name" >/dev/null 2>&1 || true
done

for port in "$PORT" "$ADMIN_PORT"; do
  echo "Checking for existing process on port $port..."
  PIDS=$(lsof -ti tcp:"$port" 2>/dev/null || true)
  if [ -n "$PIDS" ]; then
    echo "Killing existing process(es) on port $port: $PIDS"
    kill -9 $PIDS 2>/dev/null || true
    sleep 1
  fi
done

mkdir -p logs
pm2 start ecosystem.config.js
# Persist the process list for `pm2 resurrect`/startup -- best-effort only:
# the apps keep running even if saving the dump fails (e.g. read-only HOME).
pm2 save || true

echo ""
echo "Started under PM2:"
echo "  API     '$APP_NAME'   on port $PORT        -> ./logs.sh"
echo "  Admin   '$ADMIN_NAME' on port $ADMIN_PORT   -> ./logs.sh admin"
echo ""
echo "  ./stop.sh     stop and remove both from PM2"
echo "  ./restart.sh  full stop + port-clean + start of both"
