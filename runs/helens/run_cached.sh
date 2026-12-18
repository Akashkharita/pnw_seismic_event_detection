#!/bin/bash
# Detection on the 2023 - Jan 2025 station-days already in the IRIS cache (prefetch); 2025 waits for IRIS's daily quota.
cd /home/ak287/pnw_seismic_event_detection/src
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start 2023-01-01 --end 2025-01-31 --out /data/wsd01/ak287/helens/det \
  --station_lists /data/wsd01/ak287/helens/lists --weights ../models/quakexnet_v13/best.pt --velocity --io_threads 8 \
  --iris_cache /data/wsd01/ak287/iris_cache
echo DETECT_DONE
