#!/bin/bash
# Rainier benchmark (src/retrain/bench.py); resumable: fetch skips existing wave/*.npz; delete a partial picks.csv before rerun
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/bench
[ -f $O/picks.csv ] || { ~/miniconda3/envs/surface/bin/python src/retrain/pick_summit.py fetch --out $O --procs 24 || exit 1
  PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out $O || exit 1; }
~/miniconda3/envs/surface/bin/python src/retrain/bench.py label --out $O || exit 1
~/miniconda3/envs/surface/bin/python src/retrain/bench.py eval --out $O --models v6=models/quakexnet_v6/best.pt v13=models/quakexnet_v13/best.pt || exit 1
echo BENCH_DONE
