#!/bin/bash
# October 2024 on two networks: s17 (selected 17) and c8 (8 core stations, 2010-2025); association -> split -> dedup.
set -e
cd /home/ak287/pnw_seismic_event_detection
T=/data/wsd01/ak287/tiers_2024_10
S17="UW.STAR UW.RCM UW.RCS CC.OBSR UW.RER CC.PANH UW.LON UW.FMW CC.MILD CC.PARA CC.COPP CC.GNOB CC.PR05 CC.RUSH CC.PR04 CC.OPCH CC.LONR"
C8="UW.STAR UW.RCM UW.RCS CC.OBSR UW.RER CC.PANH UW.LON UW.FMW"
for net in s17 c8; do
  [ $net = s17 ] && L="$S17" || L="$C8"
  D=$T/$net; mkdir -p $D/det/2024 $D/env/2024
  for s in $L; do
    ln -sf $PWD/data/detection_gpu/2024/${s}_202410* $D/det/2024/ 2>/dev/null || true
    ln -sf $PWD/data/envelopes/2024/${s}_202410* $D/env/2024/ 2>/dev/null || true
    for d in 20240930 20241101; do ln -sf $PWD/data/envelopes/2024/${s}_$d.npz $D/env/2024/ 2>/dev/null || true; done
  done
  (cd src && ~/miniconda3/envs/amploc/bin/python associate_catalog.py --det $D/det --env $D/env --out $D/catalog --workers 12)
  ~/miniconda3/envs/surface/bin/python src/stations/event_split.py --cat $D/catalog --env $D/env --out $D/split --workers 12
  ~/miniconda3/envs/surface/bin/python src/stations/split_catalog.py --cat $D/catalog --split $D/split/split.csv --out $D/catalog_split
done
echo TIERS_DONE
