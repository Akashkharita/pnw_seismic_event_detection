#!/bin/bash
# Detached Amploc pipeline: Phase 3 (finish) -> Phase 4 -> optional Phase 5.
# Survives SSH disconnect. Reattach:  screen -r amploc_pipeline
# Progress:                           tail -f src/pipeline.log
# One-line status:                    cat src/PIPELINE_STATUS
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
CFG=amploc-1.0.0/config/rainier_config.yaml
CAT=../data/catalog_output/enveloc_located_all.csv
DB=amploc-1.0.0/data/rainier/amp_rainier.db
STATUS=PIPELINE_STATUS

say() { echo "[$(date -u +%H:%M:%S)] $*"; echo "$(date -u +%FT%TZ) $*" > $STATUS; }

# ---- Stage A: wait for the separately-launched calc-catalog to finish ----
say "STAGE A: waiting for calc-catalog"
while screen -ls 2>/dev/null | grep -q amploc_catalog; do sleep 60; done
CODA=$(sqlite3 $DB 'select count(*) from coda_amp')
NEV=$(sqlite3 $DB 'select count(*) from event')
NCOV=$(sqlite3 $DB 'select count(distinct event_key) from coda_amp')
PCT=$(sqlite3 $DB "select cast(100.0*$NCOV/max($NEV,1) as int);")
EXITLINE=$(grep -o 'EXIT CODE: [0-9]*' amploc-1.0.0/calc_catalog_exit.log 2>/dev/null | tail -1)
say "STAGE A done. coda_amp=$CODA rows, $NCOV/$NEV events with coda (${PCT}%), $EXITLINE"

# Gate on an ABSOLUTE event count, not a percentage.
#
# A percentage gate was wrong twice over. calc-catalog can exit 0 having done
# nothing (stage 1 inserts every event row, then collect_event_data_with_retry()
# skips each already-present event and the coda stage bails with "No events to
# process"), so the denominator is full even when no work happened -- that is how
# a crashed run produced 82/2802 with a clean exit 0. But the denominator is also
# unreachable: only events with a USGS P pick can yield coda (797/2802 = 28%),
# and beyond ~150 km the lapse-time cut (coeff * S-O time > max elapsed_time)
# rejects every window, so the ceiling is ~19%. A 30% gate could never pass, no
# matter how well the run went.
#
# What the corrections actually need is enough earthquakes per station, which is
# a count, not a share of a catalog whose far half was never usable. Rautian &
# Khalturin style coda corrections stabilise in the low hundreds of events.
MIN_CODA_EVENTS=${MIN_CODA_EVENTS:-400}
if [ ! -f SKIP_CODA_CHECK ] && [ "${NCOV:-0}" -lt "$MIN_CODA_EVENTS" ]; then
  say "ABORT: only $NCOV events have coda amplitudes (need $MIN_CODA_EVENTS)."
  say "Resume the chunked, segfault-resistant catalog run:"
  say "  cd src && screen -dmS amploc_catalog bash -c 'python run_calc_catalog_chunked.py 2>&1 | tee -a chunked.log'"
  say "Then restart: cd src && screen -dmS amploc_pipeline bash -c './run_pipeline.sh 2>&1 | tee -a pipeline.log'"
  say "Override the threshold with MIN_CODA_EVENTS=N, or bypass with: touch src/SKIP_CODA_CHECK"
  exit 1
fi

# ---- Stage B: coda plots (inspection artefact) ----
say "STAGE B: plot-coda"
python amploc_pnw.py plot-coda $CFG || say "STAGE B plot-coda returned $? (continuing)"

# ---- Stage C: station corrections ----
say "STAGE C: calc-corrections"
python amploc_pnw.py calc-corrections $CFG
rc=$?
# Filename carries the method_key, which is coda_corr_method.lastrowid and so
# increments on every run (azimuth-subset tests included). Globbing on a fixed
# M1 missed every file after the first run; take the newest method_key instead.
CORRGLOB='amploc-1.0.0/data/rainier/corrections/rainierCorrections_M*_*.txt'
MK=$(ls $CORRGLOB 2>/dev/null | sed -E 's/.*_M([0-9]+)_.*/\1/' | sort -n | tail -1)
NCORR=$(ls amploc-1.0.0/data/rainier/corrections/rainierCorrections_M${MK}_*.txt 2>/dev/null | wc -l)
say "STAGE C done rc=$rc, method_key=$MK, correction files=$NCORR"
if [ "$NCORR" -eq 0 ]; then
  say "ABORT: no correction files produced; Phase 4/5 would be meaningless"
  exit 1
fi

# ---- Stage C2: minimum-N gate (review section 6.3) ----
# calc-corrections writes a correction for any station it can form a ratio for,
# down to a single observation, and apply_correction_file() ignores the nobs
# column it reads. Drop station-frequency pairs below MIN_CORR_N from the
# correction files (the DB keeps every row; originals kept as *.ungated) and
# write an audit list of exactly what was dropped and why.
MIN_CORR_N=${MIN_CORR_N:-20}
say "STAGE C2: minimum-N gate (n >= $MIN_CORR_N) on method_key=$MK"
python review/gate_corrections.py --min-n "$MIN_CORR_N" --method-key "$MK" \
    2>&1 | tee corrections_gate.log
NLEFT=$(cat amploc-1.0.0/data/rainier/corrections/rainierCorrections_M${MK}_*.txt 2>/dev/null | wc -l)
say "STAGE C2 done, $NLEFT correction rows survive the gate -- see src/corrections_gate.log"
if [ "$NLEFT" -eq 0 ]; then
  say "ABORT: gate removed every correction; check MIN_CORR_N"
  exit 1
fi

# ---- Stage C3: point the location stage at the corrections we just made ----
# The config's method_key selects the correction file at location time and does
# NOT track calc-corrections. See review/set_method_key.py for why this matters
# and how it fails silently if skipped.
say "STAGE C3: setting config method_key -> $MK"
cp -n $CFG ${CFG}.bak-methodkey 2>/dev/null || true
python review/set_method_key.py "$CFG" "$MK" || { say "ABORT: could not set method_key"; exit 1; }
GOTMK=$(sed -n 's/^method_key: *\([0-9][0-9]*\).*/\1/p' $CFG | head -1)
if [ "$GOTMK" != "$MK" ]; then
  say "ABORT: config method_key is '$GOTMK', expected '$MK'"
  exit 1
fi
say "STAGE C3 done, method_key=$GOTMK -> rainierCorrections_M${MK}_*.txt"

# ---- Stage D: Phase 4 sanity check on 5 known events ----
say "STAGE D: check-configuration"
python amploc_pnw.py check-configuration $CFG || say "check-configuration rc=$? (continuing)"

say "STAGE D: Phase 4 sanity batch (5 events)"
rm -f phase4_run_log.csv
python run_amploc_batch.py --config $CFG --catalog $CAT \
    --run-log phase4_run_log.csv --limit 5 --workers 1 --checkpoint 1 \
    --event-id MR0946507 --event-id MR0959677 --event-id MR0945917 \
    --event-id MR0939169 --event-id MR0945327
say "STAGE D: Phase 4 comparison"
python amploc_results.py --db $DB --run-log phase4_run_log.csv --catalog $CAT \
    --min-stas 4 --min-residual 0.6 --max-gap 270 \
    --out phase4_vs_enveloc.csv 2>&1 | tee phase4_report.txt
say "STAGE D done -- see src/phase4_report.txt"

# ---- Stage E: Phase 5 full batch, only if explicitly authorised ----
if [ ! -f PHASE5_GO ]; then
  say "STOPPED after Phase 4 (no PHASE5_GO flag). Review src/phase4_report.txt."
  say "To launch Phase 5 later:  cd src && touch PHASE5_GO && screen -dmS amploc_batch ./run_phase5.sh"
  exit 0
fi
say "STAGE E: Phase 5 full batch"
exec ./run_phase5.sh
