#!/bin/bash
# Rebuild dashboard/live/index.html every 20 minutes while the relabel and location runs go on.
# Start: setsid nohup dashboard/live/run_live.sh >> /data/wsd01/ak287/live/live.log 2>&1 < /dev/null &
# Stop:  touch /data/wsd01/ak287/live/STOP
cd "$(dirname "$0")/../.."
while [ ! -e /data/wsd01/ak287/live/STOP ]; do
  LIVE_PROCS=6 nice -n 10 ~/miniconda3/envs/surface/bin/python dashboard/live/update.py || echo "update failed $(date -u)"
  sleep 1200
done
