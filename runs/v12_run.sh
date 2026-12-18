#!/bin/bash
# v12 = v6 recipe (velocity data, bury) + class-matched burial SNR + E/N dropout/rotation + clean/buried consistency
cd /home/ak287/pnw_seismic_event_detection
PY=/home/ak287/miniconda3/envs/surface/bin/python
D=/data/wsd01/ak287/quakexnet_retrain_vel
if [ ! -f models/quakexnet_v12/config.json ]; then
  mkdir -p models/quakexnet_v12
  $PY src/retrain/train.py --data $D --out models/quakexnet_v12 --bury 0.7 --snr_match --comp_drop 0.4 --cons 1.0 > models/quakexnet_v12/train.log 2>&1 || exit 1
fi
M="v6=models/quakexnet_v6/best.pt v12=models/quakexnet_v12/best.pt"
$PY src/retrain/eval_snr.py --data $D --models $M --out models/quakexnet_v12/eval_snr_pnwml > models/quakexnet_v12/eval_snr_pnwml.log 2>&1
$PY src/retrain/eval_snr.py --data $D --models $M --rnoise_share 1 --out models/quakexnet_v12/eval_snr_rainier > models/quakexnet_v12/eval_snr_rainier.log 2>&1
cd src
for r in "2014-01-15 2014-01-22" "2016-06-01 2016-06-08" "2019-07-01 2019-07-08"; do
  set -- $r
  $PY daily_detection_gpu.py --start $1 --end $2 --out /data/wsd01/ak287/gate_v12 --weights ../models/quakexnet_v12/best.pt --io_threads 8 --save_probs --velocity --stations OBSR,RCM,RCS,STAR,PR04
done
$PY retrain/gate_compare.py v6 v10 v12 > /data/wsd01/ak287/gate_v12/compare.txt 2>&1
echo V12_DONE
