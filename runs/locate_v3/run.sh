#!/bin/bash
# Locations for catalog v3 (558,236 events, every label), same methods as the v2 catalog locations (src/locate:
# extract.py -> xcor.py -> locate.py). Events and ids from the v3 split catalog (RELABEL_CATALOG; ids v2_<v3 event_id>,
# not the v2 ids), day events from relabel_v3. Extraction in six date ranges at once, split by event-stations
# (2022-25 events have ~21 stations each, 2010-15 ~8, and a4 time goes with event-stations); xcor and locate each in
# their own loop behind them (both ~5 CPU-s per event). Resumable: rerun. Logs extract_<start>.log, xcor.log, locate.log.
# Start: setsid nohup ./run.sh >> run.log 2>&1 < /dev/null &
O=/data/wsd01/ak287/locate_v3
export RELABEL_CATALOG=/data/wsd01/ak287/catalog_v3/catalog_split/events.csv
export RELABEL_DAYS=/data/wsd01/ak287/relabel_v3/days
# only the 16 v3 catalog stations (user choice 26 Nov, Q&A card loc-stations); the all-station start is in days_allsta
export LOC_STATIONS=UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR
# one BLAS thread per worker: unset, each xcor worker started ~45 threads (load 130 on 48 cores, 26 Nov)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/ak287/pnw_seismic_event_detection
extract() {   # $1 start, $2 end
  for i in $(seq 1 20); do
    PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/locate/extract.py \
      --out $O --start $1 --end $2 --procs 6 && { echo EXTRACT_DONE; return; }
    echo "CRASH $i $(date)"; sleep 120
  done
  echo EXTRACT_GAVE_UP
}
R="2010-01-01 2016-01-01 2020-01-01 2022-01-01 2023-07-01 2024-09-01 2026-01-02"
set -- $R
while [ $# -gt 1 ]; do extract $1 $2 >> $O/extract_$1.log 2>&1 & shift; done
ext_done() { [ $(grep -lE "EXTRACT_DONE|EXTRACT_GAVE_UP" $O/extract_20*.log 2>/dev/null | wc -l) = 6 ]; }
(
  while true; do
    last=0; ext_done && last=1
    ~/miniconda3/envs/enveloc/bin/python src/locate/xcor.py --out $O --start 2010-01-01 --end 2026-01-02 --procs 12 >> $O/xcor.log 2>&1
    [ $last = 1 ] && { echo XCOR_DONE >> $O/xcor.log; exit 0; }
    sleep 600
  done
) &
while true; do
  last=0; grep -q XCOR_DONE $O/xcor.log 2>/dev/null && last=1
  ~/miniconda3/envs/surface/bin/python src/locate/locate.py --out $O --start 2010-01-01 --end 2026-01-02 --procs 12 >> $O/locate.log 2>&1
  [ $last = 1 ] && { echo LOCATE_V3_DONE >> $O/locate.log; exit 0; }
  sleep 600
done
