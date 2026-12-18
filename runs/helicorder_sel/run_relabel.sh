#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
RELABEL_CATALOG=/data/wsd01/ak287/helicorder_sel/catalog_split/events.csv RELABEL_IRIS_CACHE=/data/wsd01/ak287/helicorder/iris_cache PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src   ~/miniconda3/envs/seisbench-310/bin/python src/retrain/relabel_stream.py stream --out /data/wsd01/ak287/helicorder_sel/relabel --start 2026-11-13 --end 2026-11-20 --procs 16 && OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/relabel_stream.py label --out /data/wsd01/ak287/helicorder_sel/relabel && echo RELABEL_DONE
