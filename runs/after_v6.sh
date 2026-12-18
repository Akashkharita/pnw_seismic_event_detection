#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
PY=/home/ak287/miniconda3/envs/surface/bin/python
until [ -f models/quakexnet_v6/config.json ]; do sleep 20; done
$PY src/retrain/eval_snr.py --data /data/wsd01/ak287/quakexnet_retrain_vel --models v6=models/quakexnet_v6/best.pt --out models/quakexnet_v6/eval_snr > models/quakexnet_v6/eval_snr.log 2>&1
cd src
for r in "2014-01-15 2014-01-22" "2016-06-01 2016-06-08" "2019-07-01 2019-07-08"; do
  set -- $r
  $PY daily_detection_gpu.py --start $1 --end $2 --out /data/wsd01/ak287/gate_v6 --weights ../models/quakexnet_v6/best.pt --io_threads 8 --save_probs --velocity --stations OBSR,RCM,RCS,STAR,PR04
done
echo AFTER_V6_DONE
