#!/bin/bash
# Retry of the 2023-25 station-days IRIS refused for rate limiting (run 1 used 8 I/O threads). Resumable.
cd /home/ak287/pnw_seismic_event_detection/src
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start 2023-01-01 --end 2025-11-22 --out /data/wsd01/ak287/helens/det \
  --station_lists /data/wsd01/ak287/helens/lists --weights ../models/quakexnet_v13/best.pt --velocity --io_threads 2
echo DETECT_DONE
