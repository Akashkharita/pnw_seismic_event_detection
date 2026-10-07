#!/bin/bash
# Phase 5: full su-class batch. Detached; resumable (re-run to continue).
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
WORKERS=${WORKERS:-40}
echo "$(date -u +%FT%TZ) PHASE 5 running, workers=$WORKERS" > PIPELINE_STATUS
python run_amploc_batch.py \
    --config amploc-1.0.0/config/rainier_config.yaml \
    --catalog ../data/catalog_output/enveloc_located_all.csv \
    --run-log amploc_run_log.csv \
    --workers $WORKERS --checkpoint 50 2>&1 | tee -a amploc_batch.log
echo "$(date -u +%FT%TZ) PHASE 5 exited rc=$?" > PIPELINE_STATUS
