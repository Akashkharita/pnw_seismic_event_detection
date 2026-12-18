#!/bin/bash
# Rebuild the helicorder dashboard data for one week (dates set in make_station_lists.py, prefetch.py and export.py).
# Work folder: /data/wsd01/ak287/helicorder. Run from the repo root.
set -e
W=/data/wsd01/ak287/helicorder; PY=~/miniconda3/envs/surface/bin/python
$PY dashboard/helicorder/make_station_lists.py        # CC+UW stations in the detection bbox
$PY dashboard/helicorder/prefetch.py                  # IRIS station-days -> $W/iris_cache
(cd src && $PY daily_detection_gpu.py --start 2026-11-13 --end 2026-11-19 --out $W/det --station_lists $W/station_lists \
    --iris_cache $W/iris_cache --io_threads 8 --save_probs)                                   # stage 1: QuakeXNet v3
(cd src && $PY envelope_pass.py --det $W/det --out $W/env --station_lists $W/station_lists --iris_cache $W/iris_cache --workers 12)
(cd src && ~/miniconda3/envs/amploc/bin/python associate_catalog.py --det $W/det --env $W/env --out $W/catalog --workers 12)
RELABEL_CATALOG=$W/catalog/events.csv RELABEL_IRIS_CACHE=$W/iris_cache PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src \
    ~/miniconda3/envs/seisbench-310/bin/python src/retrain/relabel_stream.py stream --out $W/relabel --start 2026-11-13 --end 2026-11-20 --procs 16
OMP_NUM_THREADS=4 $PY src/retrain/relabel_stream.py label --out $W/relabel             # stage 2: event classifier
$PY dashboard/helicorder/export.py                    # data/meta.json + data/<NET.STA>.txt
