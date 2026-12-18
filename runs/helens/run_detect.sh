#!/bin/bash
# v13 as a detector on the St Helens core stations, only on the needed days (station lists in /data/wsd01/ak287/helens/lists). Resumable.
cd /home/ak287/pnw_seismic_event_detection/src
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start 2010-08-08 --end 2025-11-22 --out /data/wsd01/ak287/helens/det \
  --station_lists /data/wsd01/ak287/helens/lists --weights ../models/quakexnet_v13/best.pt --velocity --io_threads 8
echo DETECT_DONE
