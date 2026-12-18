#!/bin/bash
# old model (v3) through the same event-level pipeline, for the comparison dashboard
cd /home/ak287/pnw_seismic_event_detection
PY=/home/ak287/miniconda3/envs/surface/bin/python
for O in /data/wsd01/ak287/event_net_v3 /data/wsd01/ak287/event_net_summit_v3; do
  [ -f $O/qxn.csv ] || $PY src/retrain/event_net.py qxn --out $O --models v3=src/models/quakexnet/base.pt.v3 || exit 1
done
$PY src/retrain/event_net.py fair --out /data/wsd01/ak287/event_net_v3 --summit_out /data/wsd01/ak287/event_net_summit_v3 --model v3 || exit 1
echo V3_DONE
