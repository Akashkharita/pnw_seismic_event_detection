#!/bin/bash
# v10 = v6 recipe + cleaned noise (noise_clean.py) with Rainier noise share 0.5; v11 = same, PNWML noise only
cd /home/ak287/pnw_seismic_event_detection
PY=/home/ak287/miniconda3/envs/surface/bin/python
D=/data/wsd01/ak287/quakexnet_retrain_vel_clean
for v in v10 v11; do
  [ $v = v10 ] && X="--rnoise_share 0.5" || X=""
  if [ ! -f models/quakexnet_$v/config.json ]; then
    mkdir -p models/quakexnet_$v
    $PY src/retrain/train.py --data $D --out models/quakexnet_$v --bury 0.5 $X > models/quakexnet_$v/train.log 2>&1 || exit 1
  fi
done
M="v6=models/quakexnet_v6/best.pt v8=models/quakexnet_v8/best.pt v10=models/quakexnet_v10/best.pt v11=models/quakexnet_v11/best.pt"
$PY src/retrain/eval_snr.py --data $D --models $M --out models/quakexnet_v10/eval_snr_pnwml > models/quakexnet_v10/eval_snr_pnwml.log 2>&1
$PY src/retrain/eval_snr.py --data $D --models $M --rnoise_share 1 --out models/quakexnet_v10/eval_snr_rainier > models/quakexnet_v10/eval_snr_rainier.log 2>&1
cd src
for v in v10 v11; do
  for r in "2014-01-15 2014-01-22" "2016-06-01 2016-06-08" "2019-07-01 2019-07-08"; do
    set -- $r
    $PY daily_detection_gpu.py --start $1 --end $2 --out /data/wsd01/ak287/gate_$v --weights ../models/quakexnet_$v/best.pt --io_threads 8 --save_probs --velocity --stations OBSR,RCM,RCS,STAR,PR04
  done
done
echo V10_DONE
