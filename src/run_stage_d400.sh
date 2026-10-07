#!/bin/bash
# Stage D at n=400 with the 2026-09-07 fixes applied.
#
# Why this re-run exists. The six-band Stage-D100 put Amploc a median 11.7 km
# from ENVELOC. Diagnosing it found the dominant cause to be the 1.5 and 3 Hz
# bands: the LS forward model fits log(A) + B*r against log(r) with BOTH the
# intercept log(a0) and the slope free, so the only term carrying absolute
# distance scale is B = pi*f/(Q*beta). At 1.5 Hz that is 0.0067 /km and the
# problem is very nearly scale-degenerate -- the solution slides radially out
# to the grid boundary. Measured per band on that run:
#     1.5 Hz  n=16  median 13.3 km from summit   0% within 5 km  median dE -11.7 km
#     3.0 Hz  n= 8  median  9.3 km              25%              median dE  +0.4 km
#     6.0 Hz  n= 4  median  3.1 km              75%              median dE  +2.1 km
# Re-filtering the existing solutions to freq >= 6 halved the error (11.7 ->
# 5.9 km vs ENVELOC) but left only 4 of 100 events, far too few to decide
# Phase 5 on. Hence 400 events.
#
# Changes since the D100 run:
#   config     freq [1.5,3,6,9,12,15] -> [6,9,12,15] (fmin/fmax index-aligned)
#   config     amp_method_id 100 -> 101  (keeps these rows separable in amp_loc)
#   config     min_stas 8 -> 5           (only 1 of 70 D100 rows had n_sta>=8)
#   locgrid    check_edge now inclusive  (5 rows sat exactly on the margin)
#   all_amp_.. check_edge_catalog(check_depth=True) (6 rows escaped the z grid)
#   amploc_results.py  filters run BEFORE the per-window collapse, and the
#                      collapse no longer ranks by R^2 (see its docstring)
#
# Resumable: run_amploc_batch.py appends every completed event_id to the run
# log and skips what is already there, so a crash or a re-run continues.
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
# Without this a SIGSEGV in a worker is completely silent: the child dies,
# p.join() returns, and the parent logs "all workers finished". That is how the
# first D100 attempt lost 20 of 100 events with no trace.
export PYTHONFAULTHANDLER=1
CFG=amploc-1.0.0/config/rainier_config.yaml
CAT=review/stage_d_sample400.csv
DB=amploc-1.0.0/data/rainier/amp_rainier.db
LOG=stage_d400_run_log.csv
MID=101
STATUS=STAGE_D400_STATUS

say() { echo "[$(date -u +%H:%M:%S)] $*"; echo "$(date -u +%FT%TZ) $*" > $STATUS; }

MK=$(sed -n 's/^method_key: *\([0-9][0-9]*\).*/\1/p' $CFG | head -1)
FQ=$(sed -n 's/^freq: *\(.*\)$/\1/p' $CFG | head -1)
say "START: 400 events, corrections method_key=$MK, freq=$FQ, amp_method_id=$MID"

python run_amploc_batch.py --config $CFG --catalog $CAT \
    --run-log $LOG --limit 400 --workers 4 --checkpoint 5
NLOG=$(cat ${LOG%.csv}.w*.csv $LOG 2>/dev/null | grep -vc "^event_id," || echo 0)
say "batch done, $NLOG events in run log"

# Every report reads --amp-method-id 101 so the old six-band rows in amp_loc
# cannot leak in. Report A is the candidate production setting; B and C bracket
# it so the effect of each threshold is visible rather than assumed.
say "report A: production candidate (min_stas>=5, gap<=200, freq>=6, edge>=14 km rejected)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
    --pick-by n_sta --min-stas 5 --min-residual 0.0 --max-gap 200 \
    --min-freq 6 --reject-edge-km 14 \
    --out stage_d400_A_production.csv 2>&1 | tee stage_d400_A.txt

say "report B: loose (min_stas>=4, gap<=270)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
    --pick-by n_sta --min-stas 4 --min-residual 0.0 --max-gap 270 \
    --min-freq 6 --reject-edge-km 14 \
    --out stage_d400_B_loose.csv 2>&1 | tee stage_d400_B.txt

say "report C: no quality gate at all (what the raw solutions look like)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
    --pick-by n_sta \
    --out stage_d400_C_raw.csv 2>&1 | tee stage_d400_C.txt

# Per-band accuracy is the number that decides whether [6,9,12,15] should be
# narrowed further. On D100 6 Hz looked best and 15 Hz worst, but on n=4 and
# n=11 respectively -- this run is what makes that comparison mean something.
say "report D: per-band breakdown"
for f in 6 9 12 15; do
  echo "=== freq $f only ==="
  python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
      --pick-freq $f --min-stas 4 --max-gap 270 --reject-edge-km 14 2>&1 \
    | grep -E "restricted to|joined to|passing quality|p50 |within  5|within 10|dist from summit"
done 2>&1 | tee stage_d400_D_perband.txt

say "DONE -- see src/stage_d400_A.txt (production candidate), _B, _C, _D_perband"
