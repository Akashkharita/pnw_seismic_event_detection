#!/bin/bash
# Step 3: Z-only old-site labels (src/trends/old_labels.py) for every event >= 3 old sites detected, then labels.csv.
# Resumable (days with DONE are skipped). Start: setsid nohup ./run.sh >> run.log 2>&1 < /dev/null &
cd /home/ak287/pnw_seismic_event_detection
export PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src
~/miniconda3/envs/seisbench-310/bin/python src/trends/old_labels.py stream --start 2010-01-01 --end 2026-01-01 --procs 10 2>&1 | grep -v "Missing mount"
~/miniconda3/envs/surface/bin/python src/trends/old_labels.py label
echo OLD_DONE
