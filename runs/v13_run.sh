#!/bin/bash
# v13 = v6 recipe (velocity data, bury 0.5) + curated short summit su (summit_su.py, capped 600/station for train/val)
cd /home/ak287/pnw_seismic_event_detection
PY=/home/ak287/miniconda3/envs/surface/bin/python
D=/data/wsd01/ak287/quakexnet_retrain_vel_summit
D0=/data/wsd01/ak287/quakexnet_retrain_vel
if [ ! -f models/quakexnet_v13/config.json ]; then
  mkdir -p models/quakexnet_v13
  $PY src/retrain/train.py --data $D --out models/quakexnet_v13 --bury 0.5 > models/quakexnet_v13/train.log 2>&1 || exit 1
fi
M="v6=models/quakexnet_v6/best.pt v13=models/quakexnet_v13/best.pt"
$PY src/retrain/eval_snr.py --data $D0 --models $M --out models/quakexnet_v13/eval_snr_pnwml > models/quakexnet_v13/eval_snr_pnwml.log 2>&1
$PY src/retrain/eval_snr.py --data $D --models $M --out models/quakexnet_v13/eval_snr_summit > models/quakexnet_v13/eval_snr_summit.log 2>&1
cd src
for r in "2014-01-15 2014-01-22" "2016-06-01 2016-06-08" "2019-07-01 2019-07-08"; do
  set -- $r
  $PY daily_detection_gpu.py --start $1 --end $2 --out /data/wsd01/ak287/gate_v13 --weights ../models/quakexnet_v13/best.pt --io_threads 8 --save_probs --velocity --stations OBSR,RCM,RCS,STAR,PR04
done
$PY retrain/gate_compare.py v6 v13 > /data/wsd01/ak287/gate_v13/compare.txt 2>&1
echo V13_DONE
