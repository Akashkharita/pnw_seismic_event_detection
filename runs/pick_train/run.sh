#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/pick_train
~/miniconda3/envs/amploc/bin/python src/retrain/pick_summit.py sample_train --out $O || exit 1
~/miniconda3/envs/surface/bin/python src/retrain/pick_summit.py fetch --out $O --procs 16 || exit 1
PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out $O || exit 1
echo PICK_DONE
