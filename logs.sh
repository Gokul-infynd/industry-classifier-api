#!/bin/bash
cd "$(dirname "$0")"
pm2 logs industry-classifier-api "$@"
