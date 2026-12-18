#!/bin/bash
# Helicorder week on the 16-station network (GNOB dropped 24 Nov, Wes): association -> split -> dedup -> stage 2 (16) -> export.
set -e
cd /home/ak287/pnw_seismic_event_detection
W2=/data/wsd01/ak287/helicorder_sel
S=UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR
(cd src && ~/miniconda3/envs/amploc/bin/python associate_catalog.py --det $W2/det16 --env $W2/env --out $W2/catalog16 --workers 12)
~/miniconda3/envs/surface/bin/python src/stations/event_split.py --cat $W2/catalog16 --env /data/wsd01/ak287/helicorder/env --out $W2/split16 --workers 12
~/miniconda3/envs/surface/bin/python src/stations/split_catalog.py --cat $W2/catalog16 --split $W2/split16/split.csv --out $W2/catalog_split16
RELABEL_STATIONS=$S RELABEL_CATALOG=$W2/catalog_split16/events.csv RELABEL_IRIS_CACHE=/data/wsd01/ak287/helicorder/iris_cache PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/relabel_stream.py stream --out $W2/relabel16 --start 2026-11-13 --end 2026-11-20 --procs 16
RELABEL_STATIONS=$S RELABEL_CATALOG=$W2/catalog_split16/events.csv OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/relabel_stream.py label --out $W2/relabel16
OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/stations/stage2_subset_eval.py > $W2/stage2_eval16.txt
echo V6_DONE
