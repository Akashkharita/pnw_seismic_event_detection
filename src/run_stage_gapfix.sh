#!/bin/bash
# Verification run for the data-gap fix (amp_processing.get_processed_stream now
# drops gappy traces instead of letting detect_clip kill the whole event).
# Identical to run_stage_sweep.sh except the config/method id, so the ONLY
# difference against amp_method_id=107 is the gap fix. Expect the 14 `error`
# events to clear.
#
# Thresholds 0.8 / 1.0 / 1.2. Measured on 358 pre-2018 solutions, the whole
# useful dynamic range is ~0.5-1.2: snr>=0.5 was identical to snr>=0.0 (no
# station sits that low) and snr>=2.0 left ZERO events with 2 stations. Rungs
# outside that band are wasted compute.
#
# Optimizations, in order of what each buys:
#   dedup by station set  the ladder's rungs mostly select the SAME stations
#                         (SNR clusters: p25 0.88, p50 0.98, p75 1.09), so the
#                         inversion runs once per DISTINCT set. Measured 2.3x
#                         wall-clock on 8 events / 5 rungs (83.5 s vs 191.7 s).
#   shared prep           fetch + response + envelope + noise happen once per
#                         (event, freq) and are reused by every rung. Prep is
#                         ~1:7 against inversion time once the caches are warm.
#   day cache            whole-UTC-day waveform memo (DayCache), so a day's
#                         waveforms are fetched once, not once per event.
#   --workers 12          whole DAYS partitioned across processes, never split,
#                         so the day cache is never duplicated.
#   per-row commits       NOT batched. Batching the sqlite transaction looked
#                         like the obvious win and is the opposite: holding a
#                         write transaction open across 200 rows serialises
#                         every other worker behind SQLite's lock. The first
#                         12-worker attempt at this run logged 98/165 events as
#                         `error` (all "database is locked") at 126 s/event --
#                         the workers were sitting out busy_timeout, not
#                         computing. Measured on 12 events x 12 workers:
#                         --commit-every 200 = 133.5 s, --commit-every 0 =
#                         44.5 s and no failures. WAL + synchronous=NORMAL
#                         (harden_sqlite) makes per-row commits cheap.
#
# This is the 400-event dress rehearsal before the 128,541-event catalog.
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
export PYTHONFAULTHANDLER=1

CFG=amploc-1.0.0/config/rainier_config_gapfix.yaml
CAT=review/stage_d_sample400.csv
DB=amploc-1.0.0/data/rainier/amp_rainier.db
LOG=stage_gapfix_run_log.csv
MID=108
THRESH=0.8,1.0,1.2
STATUS=STAGE_GAPFIX_STATUS

say() { echo "[$(date -u +%H:%M:%S)] $*"; echo "$(date -u +%FT%TZ) $*" > $STATUS; }

say "START: 400 events, thresholds=$THRESH, amp_method_id=$MID, 12 workers"

python run_snr_sweep.py --config $CFG --catalog $CAT --run-log $LOG \
    --limit 400 --thresholds $THRESH --restrict-to-enveloc-stations \
    --workers 12 --commit-every 0 2>&1 | tee stage_gapfix.log

say "run log breakdown"
python - <<'PY' 2>&1 | tee stage_gapfix_status.txt
import pandas as pd, glob
fs = sorted(glob.glob('stage_gapfix_run_log.w*.csv')) or ['stage_gapfix_run_log.csv']
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
print(f"events in run log: {len(d)}")
print(d.groupby('status').agg(n=('event_id','size'), inversions=('n_inversions','sum'),
                              locs=('n_locs','sum'), med_s=('elapsed_s','median')))
ok=(d.status=='ok').sum()
print(f"\nsolved: {ok}/{len(d)} = {100*ok/max(len(d),1):.1f}%")
print(f"total inversions run: {d.n_inversions.sum()}  (naive would be "
      f"{len(d)*2*3} = events x 2 freqs x 3 thresholds)")
print(f"wall per event: median {d.elapsed_s.median():.2f} s")
PY

say "per-threshold results"
python - <<'PY' 2>&1 | tee stage_gapfix_thresholds.txt
import sqlite3, pandas as pd, numpy as np
cx=sqlite3.connect('amploc-1.0.0/data/rainier/amp_rainier.db')
d=pd.read_sql("select snr_thresh,freq,n_sta,gap,residual,latitude,longitude "
              "from amp_loc where amp_method_id=108",cx)
CLAT,CLON=46.85194,-121.76009
d['summit_km']=np.hypot((d.longitude-CLON)*111.19*np.cos(np.radians(CLAT)),
                        (d.latitude-CLAT)*111.19)
HALF=30*0.5/2
d['edge']=(np.abs((d.longitude-CLON)*111.19*np.cos(np.radians(CLAT)))>=HALF-0.75)|\
          (np.abs((d.latitude-CLAT)*111.19)>=HALF-0.75)
print(f"amp_loc rows at amp_method_id=108: {len(d)}\n")
g=d.groupby('snr_thresh').agg(rows=('n_sta','size'), n_sta_med=('n_sta','median'),
        n_sta_max=('n_sta','max'), gap_med=('gap','median'),
        summit_km_med=('summit_km','median'), pct_at_edge=('edge','mean'))
g['pct_at_edge']=(100*g.pct_at_edge).round(0)
print(g.round(2).to_string())
print("\nper-station snr actually recorded (station_amp_loc.snr):")
s=pd.read_sql("select s.snr from station_amp_loc s join loc_to_amp l on l.amp_key=s.rowid "
              "join amp_loc a on a.event_key=l.event_key where a.amp_method_id=108 "
              "and s.snr is not null",cx)
print(f"  rows {len(s)}, min {s.snr.min():.2f}, p50 {s.snr.median():.2f}, max {s.snr.max():.2f}")
PY

say "DONE -- see src/stage_gapfix_status.txt and src/stage_gapfix_thresholds.txt"
