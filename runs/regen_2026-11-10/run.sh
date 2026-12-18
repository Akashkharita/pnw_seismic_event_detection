#!/bin/bash
# Regenerate everything downstream of the 2026-11-10 station QC (gain_low / gain_high / excess rules, src/retrain/station_qc.py):
# the 754 days with newly bad station-days (/data/wsd01/ak287/relabel/station_qc/redo_days_2026-11-10.txt).
#  1 live labels of those days (backup in backup/labels), then final labels (final_labels.py)
#  2 locations of those days (locate.py stage 3 only; backup locations_pre_qc1110.csv), su/px ids as before
#  3 event sizes (src/trends/sizes.py)
# Location uncertainty for these days is redone after the full uncertainty run ends (step 4, waits for FULL_DONE).
# Resumable: each step skips what is done. Start: setsid nohup ./run.sh >> run.log 2>&1 < /dev/null &
set -u
R=/home/ak287/pnw_seismic_event_detection; L=/data/wsd01/ak287/live; LOC=/data/wsd01/ak287/locate
DAYS=/data/wsd01/ak287/relabel/station_qc/redo_days_2026-11-10.txt; B=/data/wsd01/ak287/regen_2026-11-10/backup
PY=~/miniconda3/envs/surface/bin/python
mkdir -p $B/labels
echo "start $(date -u)"
touch $L/STOP                                     # pause the live loop (it would relabel the same days)
while ps -eo comm=,args= | grep -Eq "^python[0-9.]* .*live/update[.]py"; do sleep 30; done      # a running python update.py only
if [ ! -e STEP1_DONE ]; then
  while read d; do [ -e $L/labels/$d.csv ] && [ ! -e $B/labels/$d.csv ] && mv $L/labels/$d.csv $B/labels/; rm -f $L/labels/$d.csv; done < $DAYS
  cd $R && LIVE_PROCS=16 $PY dashboard/live/update.py && cd - >/dev/null || { echo "update.py failed"; exit 1; }
  cd $R && $PY src/retrain/final_labels.py && cd - >/dev/null || { echo "final_labels failed"; exit 1; }
  touch STEP1_DONE; echo "labels done $(date -u)"
fi
if [ ! -e STEP2_DONE ]; then
  [ -e $LOC/ids_supx_all.csv ] || { echo id; tail -q -n +2 $LOC/ids_supx_2010_2022.csv $LOC/ids_supx_2023_2025.csv $LOC/ids_supx_redo203.csv | sort -u; } > $LOC/ids_supx_all.csv
  while read d; do f=$LOC/days/$d/locations.csv; [ -e $f ] && [ ! -e $LOC/days/$d/locations_pre_qc1110.csv ] && mv $f $LOC/days/$d/locations_pre_qc1110.csv; done < $DAYS
  cd $R && OMP_NUM_THREADS=2 $PY src/locate/locate.py --out $LOC --start 2010-01-01 --end 2026-01-01 --procs 16 --ids $LOC/ids_supx_all.csv && cd - >/dev/null || { echo "locate failed"; exit 1; }
  touch STEP2_DONE; echo "locations done $(date -u)"
fi
if [ ! -e STEP3_DONE ]; then
  cd $R && $PY src/trends/sizes.py > /data/wsd01/ak287/regen_2026-11-10/sizes.log 2>&1 && cd - >/dev/null || { echo "sizes failed"; exit 1; }
  touch STEP3_DONE; echo "sizes done $(date -u)"
fi
if [ ! -e STEP4_DONE ]; then
  while ! grep -q FULL_DONE $LOC/uncert/run_full.log; do sleep 300; done
  while read d; do f=$LOC/days/$d/uncert.csv; [ -e $f ] && mv $f $LOC/days/$d/uncert_pre_qc1110.csv; done < $DAYS
  cd $R && OMP_NUM_THREADS=1 $PY src/locate/uncert.py boot --start 2010-01-01 --end 2026-01-01 --procs 36 && cd - >/dev/null || { echo "uncert failed"; exit 1; }
  touch STEP4_DONE; echo "uncertainty done $(date -u)"
fi
rm -f $L/STOP
echo REGEN_DONE
