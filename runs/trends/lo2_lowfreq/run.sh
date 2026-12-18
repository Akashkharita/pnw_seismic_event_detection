#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
export PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src
~/miniconda3/envs/seisbench-310/bin/python src/trends/lo2_lowfreq.py 2>&1 | grep -v WARNING > /data/wsd01/ak287/trends/lo2_lowfreq/run.log
