#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection/src
PY=/home/ak287/miniconda3/envs/surface/bin/python
for r in "2014-01-15 2014-01-22" "2016-06-01 2016-06-08" "2019-07-01 2019-07-08"; do
  set -- $r
  $PY daily_detection_gpu.py --start $1 --end $2 --out /data/wsd01/ak287/gate_v5 --weights ../models/quakexnet_v5/best.pt --io_threads 8 --save_probs --stations OBSR,RCM,RCS,STAR,PR04
done
echo GATE_DONE
