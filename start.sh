#!/bin/bash
# Starts the API under PM2. Kills anything already bound to the target port
# first (a crashed/orphaned prior run, a manual `uvicorn` invocation, etc.)
# so this is always safe to re-run, then replaces any existing PM2-managed
# instance of this app rather than spawning a duplicate under a new id.
set -e
cd "$(dirname "$0")"

APP_NAME="industry-classifier-api"
PORT="${APP_PORT:-2000}"

echo "Checking for existing process on port $PORT..."
PIDS=$(lsof -ti tcp:"$PORT" 2>/dev/null || true)
if [ -n "$PIDS" ]; then
  echo "Killing existing process(es) on port $PORT: $PIDS"
  kill -9 $PIDS 2>/dev/null || true
  sleep 1
fi

pm2 delete "$APP_NAME" >/dev/null 2>&1 || true

mkdir -p logs
pm2 start ecosystem.config.js
pm2 save

echo ""
echo "Started '$APP_NAME' on port $PORT under PM2."
echo "  ./logs.sh     tail logs"
echo "  ./stop.sh     stop and remove from PM2"
echo "  ./restart.sh  full stop + port-clean + start"
