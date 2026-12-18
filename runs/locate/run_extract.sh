#!/bin/bash
# Stage 1 of the catalog locations (src/locate/extract.py) for 2010-2022 (pnwstore); IDS=<csv> keeps only those events (su/px).
# Resumable: rerun this script; finished days are skipped. Restarts after a crash, at most 20 times.
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/locate
for i in $(seq 1 20); do
  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/locate/extract.py \
    --out $O --start ${START:-2010-01-01} --end ${END:-2023-01-01} --procs ${PROCS:-16} ${IDS:+--ids $IDS} && { echo EXTRACT_DONE; exit 0; }
  echo "CRASH $i $(date)"; sleep 120
done
echo EXTRACT_GAVE_UP
