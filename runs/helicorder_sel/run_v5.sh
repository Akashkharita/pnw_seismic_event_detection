#!/bin/bash
# Helicorder week on the 17-station network with UW.LON on HH: association -> split -> dedup -> stage 2 (17 stations) -> export.
set -e
cd /home/ak287/pnw_seismic_event_detection
W2=/data/wsd01/ak287/helicorder_sel
for d in catalog split catalog_split relabel17; do [ -e $W2/$d ] && mv $W2/$d $W2/${d}_lonEN; done
(cd src && ~/miniconda3/envs/amploc/bin/python associate_catalog.py --det $W2/det --env $W2/env --out $W2/catalog --workers 12)
~/miniconda3/envs/surface/bin/python src/stations/event_split.py --cat $W2/catalog --env /data/wsd01/ak287/helicorder/env --out $W2/split --workers 12
~/miniconda3/envs/surface/bin/python src/stations/split_catalog.py --cat $W2/catalog --split $W2/split/split.csv --out $W2/catalog_split
RELABEL_CATALOG=$W2/catalog_split/events.csv RELABEL_IRIS_CACHE=/data/wsd01/ak287/helicorder/iris_cache PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src   ~/miniconda3/envs/seisbench-310/bin/python src/retrain/relabel_stream.py stream --out $W2/relabel17 --start 2026-11-13 --end 2026-11-20 --procs 16
RELABEL_STATIONS=CC.COPP,CC.GNOB,CC.LONR,CC.MILD,CC.OBSR,CC.OPCH,CC.PANH,CC.PARA,CC.PR04,CC.PR05,CC.RUSH,UW.FMW,UW.LON,UW.RCM,UW.RCS,UW.RER,UW.STAR RELABEL_CATALOG=$W2/catalog_split/events.csv OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/relabel_stream.py label --out $W2/relabel17
HELI_CAT=$W2/catalog_split HELI_RELABEL=$W2/relabel17 ~/miniconda3/envs/surface/bin/python dashboard/helicorder/export.py --events
echo V5_DONE
