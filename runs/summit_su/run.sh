#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/summit_su
[ -f $O/picks.csv ] || { ~/miniconda3/envs/surface/bin/python src/retrain/pick_summit.py fetch --out $O --procs 24 || exit 1
  PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out $O || exit 1; }
~/miniconda3/envs/surface/bin/python src/retrain/summit_su.py feats --out $O --procs 32 || exit 1
~/miniconda3/envs/surface/bin/python src/retrain/summit_su.py label --out $O || exit 1
echo SUMMIT_SU_DONE
