#!/bin/bash
# Loose + channel-history fix, on the PRE-2018 events only (the half the loose
# run could not solve: 14/197). Measures whether adding UW.RCM..EHZ /
# UW.FMW..EHZ / UW.RER..EHZ to nslc recovers them. See the config header.
#
# Rationale (2026-09-09). The d369 run located 12/400 events. The cause was not
# data availability -- the run log is no_location 375, error 12, ok 12,
# no_data 1, so 399/400 events HAD waveforms -- and it was not the report-level
# filters either: report C already ran fully open (min_stas>=0, gap<=360,
# freq>=0) and still returned only 17 rows. The gate was inside the solver:
#
#   locgrid.py:336   if len(all_amps) >= min_stas:
#   locgrid.py:492   "Not enough stations above noise to get a location n < 3"
#
# with min_stas defaulting to 3 in parallel_grid_locs and all_amp_locate.py
# never passing it. So the floor was a hardcoded 3 regardless of config, which
# is why no run ever produced n_sta < 3 (stage_d369_C_raw.csv: min n_sta = 3,
# 10 of 17 rows at exactly 3). all_amp_locate.py now plumbs config min_stas
# through (backup: amploc/lib/calc/all_amp_locate.py.bak-preloose-*).
#
# `all_amps` holds only stations above snr, so snr is the real yield lever;
# min_stas just counts the survivors. Both are loosened in the config.
#
# This run is a CALIBRATION on the same 400 events, not the production catalog.
# It answers one question: with the gates open, what fraction of enveloc-located
# events get an amploc solution at all? Scale to the full catalog only after
# reading that number -- events with fewer than 2 stations above snr will still
# come back no_location, so 100% is not guaranteed by construction.
#
# Reports are deliberately ungated. Quality filtering belongs downstream, on
# the finished catalog, where n_sta / gap / residual / edge distance are all
# columns in the output CSV.
set -u
source /home/ak287/miniconda3/etc/profile.d/conda.sh
conda activate amploc
cd /home/ak287/pnw_seismic_event_detection/src
export WORKING_DIR=$PWD/amploc-1.0.0
export PYTHONFAULTHANDLER=1

CFG=amploc-1.0.0/config/rainier_config_nogate.yaml
CAT=review/stage_d_pre2018.csv
DB=amploc-1.0.0/data/rainier/amp_rainier.db
LOG=stage_nogate_run_log.csv
MID=106
STATUS=STAGE_NOGATE_STATUS

say() { echo "[$(date -u +%H:%M:%S)] $*"; echo "$(date -u +%FT%TZ) $*" > $STATUS; }

MK=$(sed -n 's/^method_key: *\([0-9][0-9]*\).*/\1/p' $CFG | head -1)
FQ=$(sed -n 's/^freq: *\(\[[^]]*\]\).*/\1/p' $CFG | head -1)
MS=$(sed -n 's/^min_stas: *\([0-9][0-9]*\).*/\1/p' $CFG | head -1)
SN=$(sed -n 's/^snr: *\([0-9.][0-9.]*\).*/\1/p' $CFG | head -1)
say "START: 400 events, method_key=$MK, freq=$FQ, min_stas=$MS, snr=$SN, amp_method_id=$MID"

python run_amploc_batch.py --config $CFG --catalog $CAT \
    --run-log $LOG --limit 200 --workers 4 --checkpoint 5 --restrict-to-enveloc-stations 2>&1 | tee stage_nogate.log

# Where the events went. This is the number the run exists for.
say "run log status breakdown"
python - <<'PY' 2>&1 | tee stage_nogate_status.txt
import pandas as pd, glob
fs = sorted(glob.glob('stage_nogate_run_log.w*.csv')) or ['stage_nogate_run_log.csv']
d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
print(f"events in run log: {len(d)}")
print(d.groupby('status').agg(n=('event_id','size'), n_locs=('n_locs','sum'),
                              med_elapsed_s=('elapsed_s','median')))
ok = (d.status == 'ok').sum()
print(f"\nsolved: {ok}/{len(d)} = {100*ok/max(len(d),1):.1f}%")
print("(same pre-2018 events: loose 7.1%, +staInfo fix 76.1% with snr gate ON)")
PY

# Ungated report: every solution amploc produced, one row per window, all bands.
say "report: ungated (no min_stas, no gap, no freq, no edge rejection)"
python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
    --pick-by n_sta \
    --out stage_nogate_all.csv 2>&1 | tee stage_nogate_report.txt

# Per-band, still ungated, to confirm 3 and 6 Hz both survive at n_sta=2.
say "report: per-band, ungated"
for f in 3 6; do
  echo "=== freq $f only ==="
  python amploc_results.py --db $DB --run-log $LOG --catalog $CAT --amp-method-id $MID \
      --pick-freq $f 2>&1 \
    | grep -E "restricted to|joined to|passing quality|p50 |within  5|within 10|dist from summit"
done 2>&1 | tee stage_nogate_perband.txt

# What the n_sta distribution looks like now -- did min_stas=2 actually open up
# the 3-station floor, or is snr still the binding constraint?
say "n_sta distribution"
python - <<'PY' 2>&1 | tee stage_nogate_nsta.txt
import pandas as pd
d = pd.read_csv('stage_nogate_all.csv')
print(f"rows: {len(d)}")
print("\nn_sta:"); print(d.n_sta.value_counts().sort_index())
print("\ngap:  "); print(d.gap.describe())
if 'amploc_vs_enveloc_km' in d:
    s = d.amploc_vs_enveloc_km.dropna()
    print(f"\nseparation from enveloc (n={len(s)}): p50 {s.median():.2f} km, max {s.max():.2f} km")
    print("NOTE: separation, not error -- enveloc is not ground truth.")
PY

say "DONE -- see src/stage_nogate_status.txt (the decisive one), stage_nogate_all.csv, _report, _perband, _nsta"
