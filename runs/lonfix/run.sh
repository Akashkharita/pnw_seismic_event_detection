#!/bin/bash
# UW.LON on HH (the station lists chose ENZ, an accelerometer, from mid-2019): detection + envelopes, then swapped in.
cd /home/ak287/pnw_seismic_event_detection/src
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start 2019-06-20 --end 2026-01-01 --out /data/wsd01/ak287/lonfix/det --station_lists /data/wsd01/ak287/lonfix/lists --io_threads 6 --save_probs && ~/miniconda3/envs/surface/bin/python envelope_pass.py --det /data/wsd01/ak287/lonfix/det --out /data/wsd01/ak287/lonfix/env --station_lists /data/wsd01/ak287/lonfix/lists --workers 8 && echo LONFIX_DONE
