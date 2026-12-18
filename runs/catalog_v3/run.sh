#!/bin/bash
# Catalog v3, step 1 (24 Nov 2026): 16-station network (GNOB dropped 24 Nov: noisy ridge site per Wes; PR05 covers that side) (LON on HH), 2010-2025: association -> 12 s onset split -> dedup.
# Stage 2 labels come later. Tier = core stations sharing the onset (A >= 5 of the core 8; B >= 5 of 17; C 3-4).
set -e
cd /home/ak287/pnw_seismic_event_detection
D=/data/wsd01/ak287/catalog_v3
S17="UW.STAR UW.RCM UW.RCS CC.OBSR UW.RER CC.PANH UW.LON UW.FMW CC.MILD CC.PARA CC.COPP CC.PR05 CC.RUSH CC.PR04 CC.OPCH CC.LONR"
for y in $(seq 2010 2025); do
  mkdir -p $D/det/$y $D/env/$y
  for s in $S17; do
    for f in data/detection_gpu/$y/${s}_*; do [ -e "$f" ] && ln -sf $PWD/$f $D/det/$y/; done
    for f in data/envelopes/$y/${s}_*; do [ -e "$f" ] && ln -sf $PWD/$f $D/env/$y/; done
  done
  echo "$y det $(ls $D/det/$y | wc -l) env $(ls $D/env/$y | wc -l)"
done
date; (cd src && ~/miniconda3/envs/amploc/bin/python associate_catalog.py --det $D/det --env $D/env --out $D/catalog --workers 16)
date; ~/miniconda3/envs/surface/bin/python src/stations/event_split.py --cat $D/catalog --env $D/env --out $D/split --workers 16 --tau 15 --mode best
date; ~/miniconda3/envs/surface/bin/python src/stations/split_catalog.py --cat $D/catalog --split $D/split/split.csv --out $D/catalog_split
date; echo V3_STEP1_DONE
