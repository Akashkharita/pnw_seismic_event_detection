#!/bin/bash
# event-level classifier (src/retrain/event_net.py); resumable: fetch skips existing npz; delete a partial picks.csv before rerun
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/event_net
PY=/home/ak287/miniconda3/envs/surface/bin/python
$PY src/retrain/event_net.py fetch --out $O --procs 24 || exit 1
[ -f $O/picks.csv ] || { PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out $O || exit 1; }
[ -f $O/qxn.csv ] || { $PY src/retrain/event_net.py qxn --out $O --models v6=models/quakexnet_v6/best.pt v13=models/quakexnet_v13/best.pt || exit 1; }
$PY src/retrain/event_net.py fit --out $O --model v13 || exit 1
$PY src/retrain/event_net.py fit --out $O --model v6 || exit 1
echo EVNET_DONE
