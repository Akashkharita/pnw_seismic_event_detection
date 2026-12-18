#!/bin/bash
# other_volcanoes.py pipeline; resumable (fetch skips wave/<id>.npz, qxn skips qxn/<id>.csv)
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/other_volcanoes
PY=/home/ak287/miniconda3/envs/surface/bin/python
$PY src/retrain/other_volcanoes.py fetch --out $O --procs 16 || exit 1
$PY src/retrain/other_volcanoes.py fetch --out $O --procs 8 || exit 1     # retry events whose IRIS fetch failed
$PY src/retrain/other_volcanoes.py qxn --out $O || exit 1
$PY src/retrain/other_volcanoes.py report --out $O || exit 1
echo OV_DONE
