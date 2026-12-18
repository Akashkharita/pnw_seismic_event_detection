#!/bin/bash
# Full relabel of catalog_v2 (src/retrain/relabel_stream.py). Resumable: rerun this script; finished days are skipped.
# Restarts after a crash (e.g. an IRIS outage), at most 20 times.
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/relabel
for i in $(seq 1 20); do
  PYTHONPATH=$O/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/relabel_stream.py \
    stream --out $O --start 2010-01-01 --end 2026-01-02 --procs 32 && { echo FULL_RUN_DONE; exit 0; }
  echo "CRASH $i $(date)"; sleep 120
done
echo FULL_RUN_GAVE_UP
