#!/bin/bash
# Catalog locations for 2023-2025 (IRIS reads via relabel_stream, shared iris_cache), su/px only (ids_supx_2023_2025.csv
# from the live labels after the 2010-25 station check). Extraction (stage 1) in the background, stages 2-3 every
# 20 min behind it, as run_extract.sh + run_follow.sh; logs extract_2023.log, follow_2023.log. Resumable: rerun.
# Start: setsid nohup ./run_2023.sh >> run_2023.log 2>&1 < /dev/null &
O=/data/wsd01/ak287/locate
export IDS=$O/ids_supx_2023_2025.csv
cd $O && START=2023-01-01 END=2026-01-02 ./run_extract.sh >> $O/extract_2023.log 2>&1 &
cd /home/ak287/pnw_seismic_event_detection
while true; do
  last=0; grep -q "EXTRACT_DONE\|EXTRACT_GAVE_UP" $O/extract_2023.log 2>/dev/null && last=1
  ~/miniconda3/envs/enveloc/bin/python src/locate/xcor.py --out $O --start 2023-01-01 --end 2026-01-02 --procs 12 --ids $IDS >> $O/follow_2023.log 2>&1
  OMP_NUM_THREADS=2 ~/miniconda3/envs/surface/bin/python src/locate/locate.py --out $O --start 2023-01-01 --end 2026-01-02 --procs 8 --ids $IDS >> $O/follow_2023.log 2>&1
  [ $last = 1 ] && { echo FOLLOW_DONE >> $O/follow_2023.log; exit 0; }
  sleep 1200
done
