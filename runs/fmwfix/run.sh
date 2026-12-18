#!/bin/bash
# FMW 2025: 39 days that were 'insufficient' in the GPU run but are complete in the shared IRIS cache now (24 Nov 2026).
set -e
cd /home/ak287/pnw_seismic_event_detection/src
F=/data/wsd01/ak287/fmwfix; C=/data/wsd01/ak287/iris_cache
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start 2025-09-13 --end 2025-12-09 --out $F/det --station_lists $F/lists --iris_cache $C --io_threads 6 --save_probs
~/miniconda3/envs/surface/bin/python envelope_pass.py --det $F/det --out $F/env --station_lists $F/lists --iris_cache $C --workers 8
echo FMWFIX_DONE
