#!/bin/bash
# Full stop + port-clean + start, rather than `pm2 restart` alone -- catches
# the case where something *other* than the PM2-managed process (a stray
# manual uvicorn run) is holding the port.
cd "$(dirname "$0")"
./stop.sh
./start.sh
