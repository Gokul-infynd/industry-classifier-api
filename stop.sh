#!/bin/bash
# Stops and removes the app from PM2's process list
# (pm2 stop alone leaves it listed as "stopped" and pm2 resurrect/startup
# would try to bring it back -- delete so a stopped state is actually
# stopped).
cd "$(dirname "$0")"
APP_NAME="industry-classifier-api"

pm2 stop "$APP_NAME" 2>/dev/null || true
pm2 delete "$APP_NAME" 2>/dev/null || true
pm2 save || true

echo "Stopped and removed '$APP_NAME' from PM2."
