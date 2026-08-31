#!/bin/bash
# Tail PM2 logs. Defaults to the API; pass "admin" for the admin panel:
#   ./logs.sh          tail API logs
#   ./logs.sh admin    tail admin panel logs
#   ./logs.sh --lines 200    (any extra args are forwarded to `pm2 logs`)
cd "$(dirname "$0")"

if [ "$1" = "admin" ]; then
  shift
  pm2 logs industry-classifier-admin "$@"
else
  pm2 logs industry-classifier-api "$@"
fi
