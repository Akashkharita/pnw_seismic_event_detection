#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
~/miniconda3/envs/surface/bin/python src/retrain/pick_summit.py fetch --out /data/wsd01/ak287/pick_summit --procs 16 || exit 1
PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out /data/wsd01/ak287/pick_summit || exit 1
echo PICK_DONE
