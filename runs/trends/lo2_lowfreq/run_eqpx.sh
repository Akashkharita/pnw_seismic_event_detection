#!/bin/bash
# does a 2 Hz high-pass keep PNSN eq (<= 20 km, 1200 random) and px (any distance, all) recognisable at RCS/LO2?
cd /home/ak287/pnw_seismic_event_detection
export PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src
PY=~/miniconda3/envs/seisbench-310/bin/python
$PY src/trends/lo2_lowfreq.py --etype px --maxdist 1000 2>&1 | grep -v WARNING > /data/wsd01/ak287/trends/lo2_lowfreq/run_px.log
$PY src/trends/lo2_lowfreq.py --etype eq --maxdist 20 --n 1200 2>&1 | grep -v WARNING > /data/wsd01/ak287/trends/lo2_lowfreq/run_eq.log
echo ALL_DONE >> /data/wsd01/ak287/trends/lo2_lowfreq/run_eq.log
