#!/bin/bash
# Clustering features for catalog v3 (src/cluster/su_cluster.py --v3): fetch the 12-min windows (16 v3 stations), then features.
# Resumable (fetched windows are kept). Start: setsid nohup ./run.sh >> run.log 2>&1 < /dev/null &
cd /home/ak287/pnw_seismic_event_detection
P=~/miniconda3/envs/surface/bin/python
$P src/cluster/su_cluster.py fetch --v3 --procs 8 && $P src/cluster/su_cluster.py features --v3 --procs 16 && echo ALL_DONE
