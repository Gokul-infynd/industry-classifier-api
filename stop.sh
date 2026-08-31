#!/bin/bash
# Stops and removes BOTH apps (API + admin panel) from PM2's process list
# (pm2 stop alone leaves them listed as "stopped" and pm2 resurrect/startup
# would try to bring them back -- delete so a stopped state is actually
# stopped).
cd "$(dirname "$0")"
APP_NAME="industry-classifier-api"
ADMIN_NAME="industry-classifier-admin"

for name in "$APP_NAME" "$ADMIN_NAME"; do
  pm2 stop "$name" 2>/dev/null || true
  pm2 delete "$name" 2>/dev/null || true
done
pm2 save || true

echo "Stopped and removed '$APP_NAME' and '$ADMIN_NAME' from PM2."
