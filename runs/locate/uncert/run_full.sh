#!/bin/bash
# Location uncertainty (src/locate/uncert.py boot, 50 draws, no new enveloc XCOR) for every located event, 2010-2025.
# The reference-run uncert.csv files were copied to uncert/ref_days/ first (same per-event seeds, so the values match).
# Resumable: days with an uncert.csv are skipped. Start: setsid nohup ./run_full.sh >> run_full.log 2>&1 < /dev/null &
cd /home/ak287/pnw_seismic_event_detection
OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/locate/uncert.py boot --start 2010-01-01 --end 2026-01-01 --procs 36
echo FULL_DONE
