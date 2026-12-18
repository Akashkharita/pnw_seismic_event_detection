#!/bin/bash
cd /home/ak287/pnw_seismic_event_detection
PY=~/miniconda3/envs/surface/bin/python
$PY src/cluster/su_cluster.py fetch --procs 8 && $PY src/cluster/su_cluster.py features --procs 24 && echo ALL_DONE
