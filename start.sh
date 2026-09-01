#!/bin/bash
# Starts the API service under PM2:
#   industry-classifier-api -- FastAPI classification API + admin panel (port 20128)
# Kills anything already bound to the target port first (a crashed/orphaned
# prior run, a manual `uvicorn` invocation, etc.) so this is always safe to
# re-run, then replaces any existing PM2-managed instance rather than
# spawning a duplicate under a new id.
#
# Auto-scales the uvicorn worker count to the host: workers = min(logical
# cores, workers affordable with ~65% of free RAM at ~1.4 GB/worker) so a big
# no-GPU server uses ALL its cores. Override with APP_WORKERS=N.
set -e
cd "$(dirname "$0")"

APP_NAME="industry-classifier-api"
PORT="${APP_PORT:-20128}"

# --- Auto-scale workers: logical cores vs memory ----------------------------
# The hot path is a mix of single-threaded work (spaCy parse, tokenizing)
# that parallelizes across PROCESSES and short multi-threaded encode bursts,
# so workers ~= logical cores with 1 BLAS thread each is the sweet spot
# (A/B-measured: 7x1 beat 4x2 and 8x1 on an 8-logical-core box). One core is
# left for Qdrant/OS; worker count is also capped by the RAM budget
# (~1.4 GB/worker), with APP_WORKERS as an explicit override.
CORES_LOGICAL=$(nproc 2>/dev/null || echo 4)
WORKER_RSS_MB=1400   # embedding model + spaCy + torch base per worker
AVAIL_MB=$(awk '/MemAvailable/ {print int($2/1024)}' /proc/meminfo 2>/dev/null)
[ -z "$AVAIL_MB" ] && AVAIL_MB=8192
MEM_WORKERS=$(( AVAIL_MB * 65 / 100 / WORKER_RSS_MB ))
[ "$MEM_WORKERS" -lt 1 ] && MEM_WORKERS=1
if [ -n "$APP_WORKERS" ]; then
  WORKERS="$APP_WORKERS"
else
  WORKERS=$(( CORES_LOGICAL - 1 ))
  [ "$WORKERS" -lt 1 ] && WORKERS=1
  [ "$WORKERS" -gt "$MEM_WORKERS" ] && WORKERS=$MEM_WORKERS
fi
# Per-worker BLAS/OpenMP threads so workers*threads ~= logical cores
THREADS=$(( CORES_LOGICAL / WORKERS ))
[ "$THREADS" -lt 1 ] && THREADS=1
export APP_WORKERS="$WORKERS"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"

pm2 delete "$APP_NAME" >/dev/null 2>&1 || true

echo "Checking for existing process on port $PORT..."
PIDS=$(lsof -ti tcp:"$PORT" 2>/dev/null || true)
if [ -n "$PIDS" ]; then
  echo "Killing existing process(es) on port $PORT: $PIDS"
  kill -9 $PIDS 2>/dev/null || true
  sleep 1
fi

mkdir -p logs
pm2 start ecosystem.config.js
# Persist the process list for `pm2 resurrect`/startup -- best-effort only:
# the app keeps running even if saving the dump fails (e.g. read-only HOME).
pm2 save || true

echo ""
echo "Started under PM2:"
echo "  API     '$APP_NAME'   on port $PORT        -> ./logs.sh"
echo "  Admin   http://host:$PORT/admin            (same process, no separate app)"
echo "  Workers $WORKERS x $THREADS thread(s)  ($CORES_LOGICAL logical cores, ~$AVAIL_MB MB free; APP_WORKERS to override)"
echo ""
echo "  ./stop.sh     stop and remove from PM2"
echo "  ./restart.sh  full stop + port-clean + start"
