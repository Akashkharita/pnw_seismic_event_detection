#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
export RELABEL_STATIONS=UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR
OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/relabel_stream.py label --out /data/wsd01/ak287/relabel_v3 && echo V3_STAGE2_DONE
