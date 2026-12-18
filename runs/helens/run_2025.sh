#!/bin/bash
# After the IRIS prefetch: detection on Feb-Nov 2025 from the cache, then events and the stack.
until grep -q "PREFETCH_DONE\|Traceback" /data/wsd01/ak287/helens/prefetch.log; do sleep 60; done
cd /home/ak287/pnw_seismic_event_detection/src
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start 2025-01-25 --end 2025-11-22 --out /data/wsd01/ak287/helens/det \
  --station_lists /data/wsd01/ak287/helens/lists --weights ../models/quakexnet_v13/best.pt --velocity --io_threads 8 \
  --iris_cache /data/wsd01/ak287/iris_cache
cd ..
~/miniconda3/envs/surface/bin/python src/helens/helens.py events
~/miniconda3/envs/surface/bin/python src/helens/helens.py stack
echo ALL_DONE
