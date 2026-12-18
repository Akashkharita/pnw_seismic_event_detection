#!/bin/bash
# Fixed-station (2010 set) relocation of the old-rule events (src/trends/fixed_loc.py). Resumable.
# Start: setsid nohup ./run.sh >> run.log 2>&1 < /dev/null &
cd /home/ak287/pnw_seismic_event_detection
OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/trends/fixed_loc.py --procs 10
