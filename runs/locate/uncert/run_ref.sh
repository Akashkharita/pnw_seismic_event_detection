#!/bin/bash
# Location uncertainty (src/locate/uncert.py) for the reference events (PNSN su/px and ESEC matched to the catalog,
# labelled su/px): enveloc bootstrap first (enveloc env, 20 draws), then every other method (50 draws). Resumable.
# Start: setsid nohup ./run_ref.sh >> run_ref.log 2>&1 < /dev/null &
cd /home/ak287/pnw_seismic_event_detection
I=/data/wsd01/ak287/locate/uncert/ids_ref.csv
OMP_NUM_THREADS=1 ~/miniconda3/envs/enveloc/bin/python src/locate/uncert.py xcor --start 2010-01-01 --end 2026-01-01 --procs 16 --ids $I
OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/locate/uncert.py boot --start 2010-01-01 --end 2026-01-01 --procs 16 --ids $I
echo REF_DONE
