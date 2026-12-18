#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
O=/data/wsd01/ak287/summit_su
[ -f $O/curated.h5 ] || ~/miniconda3/envs/surface/bin/python src/retrain/summit_su_build.py build --out $O --procs 32 || exit 1
~/miniconda3/envs/surface/bin/python src/retrain/summit_su_build.py feats --out $O --procs 32 || exit 1
echo BUILD_DONE
