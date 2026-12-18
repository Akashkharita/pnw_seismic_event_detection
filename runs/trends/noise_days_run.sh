#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
~/miniconda3/envs/surface/bin/python src/trends/lo2_noise_days.py 2>&1 | grep -v WARNING > /data/wsd01/ak287/trends/noise_days.log
