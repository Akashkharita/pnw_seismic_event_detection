#!/bin/bash
# FULL CATALOG SNR-threshold sweep: all 128,541 enveloc-located events.
#
# Launch detached so it survives the laptop closing / SSH dropping:
#     cd src && setsid nohup ./run_full_sweep.sh > full_sweep_outer.log 2>&1 &
# Then check on it any time with:
#     cat src/FULL_SWEEP_STATUS
#
# RESUMABLE AND IDEMPOTENT. run_snr_sweep.py skips every event_id already in
# the run log or its shards, and purges any DB rows an interrupted event left
# behind before recomputing it, so a kill -9 / reboot / restart costs at most
# the events that were in flight and never duplicates a solution. Verified:
# deleting 6 events from the run log and resuming left amp_loc at exactly 40
# rows with 0 duplicate (start_time, freq, snr_thresh) groups.
#
# The loop below restarts the python process if it dies (OOM, transient FDSN
# failure) and stops as soon as the run log accounts for every event.
#
# WORKERS=16, not 40. The box has 48 cores but another user was holding ~24 of
# them (load average 24 at launch), and the single SQLite file is a shared
# writer. 16 leaves headroom for both.
#
# Settings are those verified on the 400-event rehearsal (amp_method_id=108,
# 383/400 = 95.8%, zero errors):
#   thresholds 0.8 / 1.0 / 1.2  -- the measured useful range. snr>=2.0 left
#                                  ZERO events with 2 stations; 0.0 and 0.5 were
#                                  identical to each other.
#   snr_gate: false             -- SNR is recorded per station in
#                                  station_amp_loc.snr, never used to filter.
#   dedup by station set        -- 2400 naive inversions -> 1273 on the 400.
#   per-row commits             -- batching them was a 3x PESSIMISATION under
#                                  many workers (lock contention).
#   gap fix                     -- gappy traces dropped, not fatal.
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
export PYTHONFAULTHANDLER=1
export PYTHONUNBUFFERED=1

CFG=amploc-1.0.0/config/rainier_config_full.yaml
CAT=../data/catalog_output/enveloc_located_all.csv
LOG=full_sweep_run_log.csv
THRESH=0.8,1.0,1.2
WORKERS=16
MID=120
STATUS=FULL_SWEEP_STATUS
N_TOTAL=128541

say() { echo "$(date -u +%FT%TZ) $*" >> $STATUS; echo "[$(date -u +%FT%TZ)] $*"; }

progress() {
  python - "$LOG" "$N_TOTAL" <<'PY'
import glob, os, sys
import pandas as pd
log, total = sys.argv[1], int(sys.argv[2])
stem, ext = os.path.splitext(log)
n = 0
statuses = {}
for p in set(glob.glob(f"{stem}.w*{ext}") + [log]):
    if not os.path.exists(p):
        continue
    try:
        d = pd.read_csv(p)
    except Exception:
        continue
    n += len(d)
    if "status" in d.columns:
        for k, v in d.status.value_counts().items():
            statuses[k] = statuses.get(k, 0) + int(v)
print(f"{n} {total} {' '.join(f'{k}={v}' for k, v in sorted(statuses.items()))}")
PY
}

: > $STATUS
say "START full catalog: $N_TOTAL events, thresholds=$THRESH, workers=$WORKERS, amp_method_id=$MID"
say "resumable: rerun this script any time; it skips what the run log already has"

# background progress writer, so FULL_SWEEP_STATUS is always current
(
  while true; do
    sleep 300
    P=$(progress 2>/dev/null) || P="progress unavailable"
    set -- $P
    echo "$(date -u +%FT%TZ) PROGRESS $P  disk_free=$(df -h /home | tail -1 | awk '{print $4}')  load=$(cut -d' ' -f1 /proc/loadavg)" >> $STATUS
  done
) &
PROG_PID=$!
trap 'kill $PROG_PID 2>/dev/null' EXIT

for attempt in $(seq 1 40); do
  say "attempt $attempt: launching run_snr_sweep.py"
  python run_snr_sweep.py --config $CFG --catalog $CAT --run-log $LOG \
      --thresholds $THRESH --restrict-to-enveloc-stations \
      --workers $WORKERS --commit-every 0 >> full_sweep.log 2>&1
  rc=$?
  P=$(progress); set -- $P; DONE=$1
  say "attempt $attempt finished rc=$rc; run log has $DONE / $N_TOTAL events"
  if [ "$DONE" -ge "$N_TOTAL" ]; then
    say "ALL EVENTS ACCOUNTED FOR"
    break
  fi
  say "not complete -- sleeping 60 s then resuming"
  sleep 60
done

say "final summary"
python - <<'PY' >> $STATUS 2>&1
import glob, sqlite3
import numpy as np, pandas as pd
fs = sorted(glob.glob('full_sweep_run_log.w*.csv')) or ['full_sweep_run_log.csv']
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
print(f"events in run log: {len(d)}")
print(d.groupby('status').agg(n=('event_id','size'), inversions=('n_inversions','sum'),
                              locs=('n_locs','sum'), med_s=('elapsed_s','median')).to_string())
ok = (d.status == 'ok').sum()
print(f"solved: {ok}/{len(d)} = {100*ok/max(len(d),1):.1f}%")
print(f"inversions run {d.n_inversions.sum()} vs naive {len(d)*2*3}")
cx = sqlite3.connect('amploc-1.0.0/data/rainier/amp_rainier.db')
a = pd.read_sql("select snr_thresh,n_sta,gap,latitude,longitude from amp_loc "
                "where amp_method_id=120", cx)
CLAT, CLON, HALF = 46.85194, -121.76009, 7.5
dE = (a.longitude-CLON)*111.19*np.cos(np.radians(CLAT)); dN = (a.latitude-CLAT)*111.19
a['summit_km'] = np.hypot(dE, dN)
a['edge'] = (dE.abs() >= HALF-0.75) | (dN.abs() >= HALF-0.75)
print(f"\namp_loc rows at amp_method_id=120: {len(a)}")
g = a.groupby('snr_thresh').agg(rows=('n_sta','size'), n_sta_med=('n_sta','median'),
        gap_med=('gap','median'), summit_km_med=('summit_km','median'),
        at_edge=('edge','mean'))
g['at_edge'] = (100*g.at_edge).round(0)
print(g.round(2).to_string())
print("\nusable corner (n_sta>=5 and gap<=200):")
for t in sorted(a.snr_thresh.unique()):
    s = a[(a.snr_thresh == t) & (a.n_sta >= 5) & (a.gap <= 200)]
    if len(s):
        print(f"  snr>={t}: {len(s)} rows, summit median {s.summit_km.median():.2f} km, "
              f"at edge {100*s.edge.mean():.0f}%")
PY
say "DONE"
