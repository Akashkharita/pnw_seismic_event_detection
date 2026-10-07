#!/bin/bash
# Stage D at n=400 with freq = [3, 6, 9].
#
# Why this run exists. The 2026-09-07 config dropped 1.5 AND 3 Hz together, but
# the D100 per-band measurements only condemn 1.5 Hz outright:
#     1.5 Hz  n=16  median 13.3 km from summit   0% within 5 km  median dE -11.7 km
#     3.0 Hz  n= 8  median  9.3 km              25%              median dE  +0.4 km
#     6.0 Hz  n= 4  median  3.1 km              75%              median dE  +2.1 km
# 1.5 Hz shows the signature of the scale degeneracy -- B = pi*f/(Q*beta) is
# 0.0067 /km, the misfit surface is flat, and the solution slides radially out
# (dE -11.7 km). 3 Hz does not: its median dE is +0.4 km, i.e. unbiased, just
# noisy on n=8. So 3 Hz was dropped by extrapolation from 1.5 Hz, not by its
# own measurement. This run measures it on n=400.
#
# The upper end is trimmed at the same time. On D400 [6,9,12,15], 12 and 15 Hz
# kept a median of 3 stations against 6 Hz's 5, and their residuals sat at
# ~0.9-1.0 (a degenerate LS fit). With Q=200, beta=3.5 the e-folding distance
# is Q*beta/(pi*f): 37 km at 6 Hz but 15 km at 15 Hz, against a network
# aperture of 20-30 km -- the far stations simply fall below snr=1.2. Hence
# [3, 6, 9]: low enough to keep the array illuminated, high enough that
# exp(-pi*f*r/(Q*beta)) still carries distance information.
#
# Differences from run_stage_d400.sh:
#   config     rainier_config_369.yaml (freq [3,6,9], fmin [2,5,8], fmax [4,7,10])
#   config     amp_method_id 101 -> 102  (keeps these rows separable in amp_loc)
#   run log    stage_d369_run_log.csv    (a fresh log; the d400 log would make
#                                         run_amploc_batch.py skip all 400 as done)
#   reports    --min-freq 3, and report D covers 3/6/9
# Same 400 events (review/stage_d_sample400.csv), same corrections method_key,
# same min_stas/snr, so the band set is the only variable.
#
# Every event in the catalog carries an ENVELOC location by construction:
# review/make_stage_d_sample.py samples from enveloc_located_all.csv, and all
# 400 rows have non-null enveloc_latitude/longitude.
#
# Resumable: run_amploc_batch.py appends every completed event_id to the run
# log and skips what is already there, so a crash or a re-run continues.
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
export PYTHONFAULTHANDLER=1
CFG=amploc-1.0.0/config/rainier_config_369.yaml
CAT=review/stage_d_sample400.csv
DB=amploc-1.0.0/data/rainier/amp_rainier.db
LOG=stage_d369_run_log.csv
MID=102
STATUS=STAGE_D369_STATUS

say() { echo "[$(date -u +%H:%M:%S)] $*"; echo "$(date -u +%FT%TZ) $*" > $STATUS; }

MK=$(sed -n 's/^method_key: *\([0-9][0-9]*\).*/\1/p' $CFG | head -1)
FQ=$(sed -n 's/^freq: *\(.*\)$/\1/p' $CFG | head -1)
say "START: 400 events, corrections method_key=$MK, freq=$FQ, amp_method_id=$MID"

# 2>&1 | tee: without it the batch log lives only in screen's 1024-line
# scrollback, which wraps long before the run ends. The 2026-09-08 run lost the
# text of all 12 `error` events that way -- the run log records WHICH events
# failed but not why.
python run_amploc_batch.py --config $CFG --catalog $CAT \
    --run-log $LOG --limit 400 --workers 4 --checkpoint 5 2>&1 | tee stage_d369.log
NLOG=$(cat ${LOG%.csv}.w*.csv $LOG 2>/dev/null | grep -vc "^event_id," || echo 0)
say "batch done, $NLOG events in run log"

say "report A: production candidate (min_stas>=5, gap<=200, edge>=14 km rejected)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
    --pick-by n_sta --min-stas 5 --min-residual 0.0 --max-gap 200 \
    --min-freq 3 --reject-edge-km 14 \
    --out stage_d369_A_production.csv 2>&1 | tee stage_d369_A.txt

say "report B: loose (min_stas>=4, gap<=270)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
    --pick-by n_sta --min-stas 4 --min-residual 0.0 --max-gap 270 \
    --min-freq 3 --reject-edge-km 14 \
    --out stage_d369_B_loose.csv 2>&1 | tee stage_d369_B.txt

say "report C: no quality gate at all (what the raw solutions look like)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
    --pick-by n_sta \
    --out stage_d369_C_raw.csv 2>&1 | tee stage_d369_C.txt

# This is the report the run exists for: does 3 Hz hold up on n=400, and does
# it beat 6 Hz now that the array stays illuminated? Compare against
# stage_d400_D_perband.txt, which has 6/9 measured on the same 400 events.
say "report D: per-band breakdown (the point of this run)"
for f in 3 6 9; do
  echo "=== freq $f only ==="
  python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
      --pick-freq $f --min-stas 4 --max-gap 270 --reject-edge-km 14 2>&1 \
    | grep -E "restricted to|joined to|passing quality|p50 |within  5|within 10|dist from summit"
done 2>&1 | tee stage_d369_D_perband.txt

say "DONE -- see src/stage_d369_D_perband.txt (the decisive one), _A, _B, _C"
