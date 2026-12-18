#!/bin/bash
# v13 as a continuous detector (velocity input) on 16 sample days, all stations; compare with data/detection_gpu (v3)
cd /home/ak287/pnw_seismic_event_detection/src
for d in $(cat /data/wsd01/ak287/trends/det_compare_days.txt); do
  ~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start $d --end $d --out /data/wsd01/ak287/trends/det_v13 \
    --weights ../models/quakexnet_v13/best.pt --velocity --io_threads 8 --iris_cache /data/wsd01/ak287/iris_cache
done
echo ALL_DONE
