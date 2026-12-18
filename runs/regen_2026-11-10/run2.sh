#!/bin/bash
# Second pass for the 147 days added by the QC bridge rule (redo_days_2026-11-10b.txt): waits for run.sh (REGEN_DONE),
# then the same four steps for those days. Start: setsid nohup /data/wsd01/ak287/regen_2026-11-10/run2.sh >> run2.log 2>&1 < /dev/null &
set -u
R=/home/ak287/pnw_seismic_event_detection; L=/data/wsd01/ak287/live; LOC=/data/wsd01/ak287/locate
DAYS=/data/wsd01/ak287/relabel/station_qc/redo_days_2026-11-10b.txt; B=/data/wsd01/ak287/regen_2026-11-10/backup; W=/data/wsd01/ak287/regen_2026-11-10
PY=~/miniconda3/envs/surface/bin/python
echo "start $(date -u)"
while ! grep -q REGEN_DONE $W/run.log; do sleep 120; done
touch $L/STOP
while ps -eo comm=,args= | grep -Eq "^python[0-9.]* .*live/update[.]py"; do sleep 30; done
if [ ! -e $W/B1_DONE ]; then
  while read d; do [ -e $L/labels/$d.csv ] && [ ! -e $B/labels/$d.csv ] && mv $L/labels/$d.csv $B/labels/; rm -f $L/labels/$d.csv; done < $DAYS
  cd $R && LIVE_PROCS=16 $PY dashboard/live/update.py && $PY src/retrain/final_labels.py || { echo "labels failed"; exit 1; }
  touch $W/B1_DONE; echo "labels done $(date -u)"
fi
if [ ! -e $W/B2_DONE ]; then
  while read d; do f=$LOC/days/$d/locations.csv; [ -e $f ] && { [ -e $LOC/days/$d/locations_pre_qc1110.csv ] && rm $f || mv $f $LOC/days/$d/locations_pre_qc1110.csv; }; done < $DAYS
  cd $R && OMP_NUM_THREADS=2 $PY src/locate/locate.py --out $LOC --start 2010-01-01 --end 2026-01-01 --procs 40 --ids $LOC/ids_supx_all.csv || { echo "locate failed"; exit 1; }
  touch $W/B2_DONE; echo "locations done $(date -u)"
fi
if [ ! -e $W/B3_DONE ]; then
  cd $R && $PY src/trends/station_history.py > $W/station_history.log 2>&1 && $PY src/trends/sizes.py > $W/sizes.log 2>&1 || { echo "sizes failed"; exit 1; }
  touch $W/B3_DONE; echo "sizes done $(date -u)"
fi
if [ ! -e $W/B4_DONE ]; then
  while read d; do f=$LOC/days/$d/uncert.csv; [ -e $f ] && { [ -e $LOC/days/$d/uncert_pre_qc1110.csv ] && rm $f || mv $f $LOC/days/$d/uncert_pre_qc1110.csv; }; done < $DAYS
  cd $R && OMP_NUM_THREADS=1 $PY src/locate/uncert.py boot --start 2010-01-01 --end 2026-01-01 --procs 44 || { echo "uncert failed"; exit 1; }
  touch $W/B4_DONE; echo "uncertainty done $(date -u)"
fi
rm -f $L/STOP
echo REGEN2_DONE
