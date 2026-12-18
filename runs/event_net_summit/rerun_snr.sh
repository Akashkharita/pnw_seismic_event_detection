#!/bin/bash
# rerun qxn (new 2 s RMS SNR) on train/test A and summit B, then fair; old qxn.csv kept as qxn_peakmed.csv
cd /home/ak287/pnw_seismic_event_detection
PY=/home/ak287/miniconda3/envs/surface/bin/python
M="v6=models/quakexnet_v6/best.pt v13=models/quakexnet_v13/best.pt"
for O in /data/wsd01/ak287/event_net /data/wsd01/ak287/event_net_summit; do
  [ -f $O/qxn_peakmed.csv ] || mv $O/qxn.csv $O/qxn_peakmed.csv
  [ -f $O/qxn.csv ] || $PY src/retrain/event_net.py qxn --out $O --models $M || exit 1
done
O=/data/wsd01/ak287/event_net
$PY src/retrain/event_net.py fair --out $O --model v13 || exit 1
$PY src/retrain/event_net.py fair --out $O --model v6 || exit 1
echo SNR_DONE
