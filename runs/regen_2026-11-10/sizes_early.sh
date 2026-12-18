#!/bin/bash
# station history (usable days under the new QC) then event sizes, ahead of the location step; marks STEP3_DONE.
cd /home/ak287/pnw_seismic_event_detection
P=~/miniconda3/envs/surface/bin/python
$P src/trends/station_history.py > /data/wsd01/ak287/regen_2026-11-10/station_history.log 2>&1 || exit 1
$P src/trends/sizes.py > /data/wsd01/ak287/regen_2026-11-10/sizes.log 2>&1 || exit 1
touch /data/wsd01/ak287/regen_2026-11-10/STEP3_DONE
echo "station history + sizes done (run early) $(date -u)" >> /data/wsd01/ak287/regen_2026-11-10/run.log
