#!/bin/bash
# Stage D at n=100 instead of n=5.
#
# The 5-event Stage D produced exactly ONE event that passed quality filters,
# and zero under the config's own thresholds. A single separation measurement
# cannot support a Phase 5 decision either way, so this repeats it on a
# stratified random sample of 100 su events (review/stage_d_sample100.csv:
# ~6 per year 2010-2025, fixed seed, no filtering on num_stations so the
# success rate is not inflated by picking well-recorded events).
#
# Resumable: run_amploc_batch.py appends every completed event_id to the run
# log and skips what is already there, so a crash or a re-run continues.
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
# Without this a SIGSEGV in a worker is completely silent: the child dies,
# p.join() returns, and the parent logs "all workers finished". That is how
# the first attempt lost 20 of 100 events (each worker died after its 20th,
# losing the 5 rows buffered since the last checkpoint flush) with no trace.
export PYTHONFAULTHANDLER=1
CFG=amploc-1.0.0/config/rainier_config.yaml
CAT=review/stage_d_sample100.csv
DB=amploc-1.0.0/data/rainier/amp_rainier.db
LOG=stage_d100_run_log.csv
STATUS=STAGE_D100_STATUS

say() { echo "[$(date -u +%H:%M:%S)] $*"; echo "$(date -u +%FT%TZ) $*" > $STATUS; }

MK=$(sed -n 's/^method_key: *\([0-9][0-9]*\).*/\1/p' $CFG | head -1)
say "START: 100 events, corrections method_key=$MK (gated)"

python run_amploc_batch.py --config $CFG --catalog $CAT \
    --run-log $LOG --limit 100 --workers 4 --checkpoint 5
# With --workers > 1 the run log is sharded (run_amploc_batch.shard_paths),
# so $LOG itself never exists; count the shards instead.
NLOG=$(cat ${LOG%.csv}.w*.csv $LOG 2>/dev/null | grep -vc "^event_id," || echo 0)
say "batch done, $NLOG events in run log"

# Report twice. The config's own thresholds are the ones production would use;
# the looser set is what the 5-event Stage D reported against, kept so the two
# runs stay comparable.
say "report A: config thresholds (min_stas>=8, residual>=0.7, gap<=200)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT \
    --min-stas 8 --min-residual 0.7 --max-gap 200 \
    --out stage_d100_config_thresholds.csv 2>&1 | tee stage_d100_config.txt

say "report B: loose thresholds (min_stas>=4, residual>=0.6, gap<=270)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT \
    --min-stas 4 --min-residual 0.6 --max-gap 270 \
    --out stage_d100_loose_thresholds.csv 2>&1 | tee stage_d100_loose.txt

say "DONE -- see src/stage_d100_config.txt and src/stage_d100_loose.txt"
