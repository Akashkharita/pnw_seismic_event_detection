#!/bin/bash
# v14 = v13 settings with the dB spectrogram input (--logspec); C51
cd /home/ak287/pnw_seismic_event_detection
~/miniconda3/envs/surface/bin/python src/retrain/train.py --data /data/wsd01/ak287/quakexnet_retrain_vel_summit \
  --out models/quakexnet_v14_logspec --logspec > models/quakexnet_v14_logspec/train.log 2>&1
echo TRAIN_DONE >> models/quakexnet_v14_logspec/train.log
