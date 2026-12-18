#!/bin/bash
# Window-timing fix test (2 Dec 2026): ESEC days + 2025-08-11, same setup as locate_v3/run.sh plus the fix options.
O=/data/wsd01/ak287/locate_v3fix
export RELABEL_CATALOG=/data/wsd01/ak287/catalog_v3/catalog_split/events.csv
export RELABEL_DAYS=/data/wsd01/ak287/relabel_v3/days
export LOC_STATIONS=UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export AMP_GRID=dense ENV_PRE=40 ENV_ONSET=first A4_FROM=/data/wsd01/ak287/locate_v3
cd /home/ak287/pnw_seismic_event_detection
DAYS="2010-06-05 2011-06-24 2011-06-25 2011-06-26 2011-06-27 2011-06-29 2011-07-01 2011-07-02 2011-07-03 2011-07-06 2014-02-25 2015-08-13 2015-08-19 2018-07-07 2019-08-06 2019-09-27 2020-04-09 2020-07-16 2021-03-11 2021-09-13 2023-05-28 2023-08-15 2023-12-10 2024-02-10 2025-08-11"
for d in $DAYS; do
  e=$(date -u -d "$d + 1 day" +%F)
  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/locate/extract.py \
    --out $O --start $d --end $e --procs 16 --ahead 1
  ~/miniconda3/envs/enveloc/bin/python src/locate/xcor.py --out $O --start $d --end $e --procs 12
  ~/miniconda3/envs/surface/bin/python src/locate/locate.py --out $O --start $d --end $e --procs 12
done
echo TEST_DONE
