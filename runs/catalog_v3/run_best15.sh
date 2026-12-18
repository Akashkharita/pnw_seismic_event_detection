#!/bin/bash
# v3 split with the window placed where it catches most stations (--mode best) and 15 s width (user, 25 Nov). Old 12 s/first split untouched.
cd /home/ak287/pnw_seismic_event_detection
D=/data/wsd01/ak287/catalog_v3; O=$D/best15
date; ~/miniconda3/envs/surface/bin/python src/stations/event_split.py --cat $D/catalog --env $D/env --out $O/split --workers 16 --tau 15 --mode best
date; ~/miniconda3/envs/surface/bin/python src/stations/split_catalog.py --cat $D/catalog --split $O/split/split.csv --out $O/catalog_split
date; echo BEST15_SPLIT_DONE
