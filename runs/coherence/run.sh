#!/bin/bash
# Station coherence + near-station P/S for all catalog v3 events (src/stations/coherence.py). Resumable.
# Start: setsid nohup ./run.sh >> run.log 2>&1 < /dev/null &
O=/data/wsd01/ak287/coherence
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
cd /home/ak287/pnw_seismic_event_detection
~/miniconda3/envs/surface/bin/python src/stations/coherence.py env --procs 16 > $O/env.log 2>&1 &
ps_run() {
  for i in $(seq 1 20); do
    PYTHONPATH=/data/wsd01/ak287/relabel/pylib ~/miniconda3/envs/seisbench-310/bin/python src/stations/coherence.py ps "$@" --procs 6 && return
    echo "CRASH $i $(date)"; sleep 60
  done
}
ps_run --days $(cat $O/val_days.txt) >> $O/ps.log 2>&1
echo VAL_DONE >> $O/ps.log
ps_run --start 2010-01-01 --end 2026-01-02 >> $O/ps.log 2>&1
wait
echo ALL_DONE
