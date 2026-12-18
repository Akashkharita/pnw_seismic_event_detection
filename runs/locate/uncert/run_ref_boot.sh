#!/bin/bash
# Rerun only the boot stage for the reference events (after the combo / NaN-draw fix), then calibrate.
cd /home/ak287/pnw_seismic_event_detection
I=/data/wsd01/ak287/locate/uncert/ids_ref.csv
OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/locate/uncert.py boot --start 2010-01-01 --end 2026-01-01 --procs 16 --ids $I --redo
~/miniconda3/envs/surface/bin/python src/locate/uncert.py calibrate > /dev/null
echo BOOT_DONE
