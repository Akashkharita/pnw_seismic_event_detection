#!/bin/bash
# Stage 2 for catalog v3, split rebuilt 25 Nov with --mode best --tau 15 (16 stations; GNOB dropped, LON on HH): stream every v3 event (only the 16 stations are read),
# then fit the event classifier on features from the same 16 stations and label. Resumable; restarts after crashes.
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/relabel_v3
export RELABEL_CATALOG=/data/wsd01/ak287/catalog_v3/catalog_split/events.csv
export RELABEL_STATIONS=UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR
for i in $(seq 1 20); do
  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/relabel_stream.py \
    stream --out $O --start 2010-01-01 --end 2026-01-02 --procs 32 && { echo STREAM_DONE; break; }
  echo "CRASH $i $(date)"; sleep 120
done
OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/relabel_stream.py label --out $O && echo V3_STAGE2_DONE
