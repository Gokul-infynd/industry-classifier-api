#!/bin/bash
# Tail PM2 logs for the API:
#   ./logs.sh          tail API logs
#   ./logs.sh --lines 200    (any extra args are forwarded to `pm2 logs`)
cd "$(dirname "$0")"
pm2 logs industry-classifier-api "$@"
