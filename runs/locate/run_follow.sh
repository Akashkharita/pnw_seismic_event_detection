#!/bin/bash
# Stages 2 (xcor.py, enveloc env) and 3 (locate.py, surface env) behind the extraction: every 20 min, on every day
# whose previous stage is done (both scripts skip finished days). Stops after the extraction ends and one last pass.
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/locate
while true; do
  last=0; grep -q "EXTRACT_DONE\|EXTRACT_GAVE_UP" $O/extract.log 2>/dev/null && last=1
  ~/miniconda3/envs/enveloc/bin/python src/locate/xcor.py --out $O --start 2010-01-01 --end 2026-01-02 --procs ${XPROCS:-12} ${IDS:+--ids $IDS}
  OMP_NUM_THREADS=2 ~/miniconda3/envs/surface/bin/python src/locate/locate.py --out $O --start 2010-01-01 --end 2026-01-02 --procs ${LPROCS:-8} ${IDS:+--ids $IDS}
  [ $last = 1 ] && { echo FOLLOW_DONE; exit 0; }
  sleep 1200
done
