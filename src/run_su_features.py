#!/usr/bin/env python3
"""
Extract physical waveform features for Mount Rainier `su` events.

Replaces the QuakeXNet-embedding feature space (degenerate within `su`:
participation ratio 3.66/128) with named physical measurements — see
su_features.py.

Two products per event, both written incrementally so the run is resumable:

  su_features.csv    one row per event, FEATURE_NAMES plus provenance
  waveforms/*.npz    the bandpassed reference trace, cached for the
                     cross-correlation stage so it need not re-download

No location information is used. Nothing existing is overwritten.

Usage
-----
  # 200 events/year, the size the embedding prototype ran at
  python run_su_features.py --per-year 200 --workers 12

  # scale up: 2000/year over the 181,685-event clean pool
  python run_su_features.py --per-year 2000 --workers 16

  # resume an interrupted run (skips whatever the CSV already has)
  python run_su_features.py --per-year 2000 --workers 16

Rerunning with a larger --per-year is safe and additive: the sample is drawn
with a fixed seed, so a bigger draw is a superset of a smaller one for the
years that were not already exhausted.
"""

import argparse
import os
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
from obspy import UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from su_features import (FEATURE_NAMES, SNR_MIN_DB, extract_features,
                         pick_reference_trace)
from su_waveforms import clean_stream, download_event, get_fdsn_client

HERE = os.path.dirname(os.path.abspath(__file__))
CATALOG = os.path.join(HERE, '..', 'data', 'master_catalog.parquet')
OUTDIR = os.path.join(HERE, '..', 'data', 'su_features')
WAVEDIR = os.path.join(OUTDIR, 'waveforms')
FEATCSV = os.path.join(OUTDIR, 'su_features.csv')

PROV_COLS = ['event_id', 'rounded_start', 'year', 'month', 'doy', 'hour',
             'num_stations', 'frac_su', 'mean_prob', 'ref_station', 'snr_db',
             'onset', 'onset_offset_s', 'n_vertical', 'n_cand', 'n_agree',
             'onset_spread_s', 'status']

_write_lock = threading.Lock()
_counts = {'ok': 0, 'no_data': 0, 'no_detection': 0, 'error': 0}


def clean_su_pool(df):
    """
    The same clean-`su` definition the embedding notebook used, so the two
    feature spaces are compared on the same population.
    """
    return df[
        (df['most_common_class'] == 'su')
        & (df['frac_su'] >= 0.67)
        & (df['frac_eq'] < 0.1)
        & (df['high_confidence'] | df['unanimous'])
    ].copy().reset_index(drop=True)


def stratified_sample(pool, per_year, seed=42):
    """Even draw per year — recent years are far denser and would dominate."""
    return (pool.groupby('year', group_keys=False)
                .apply(lambda g: g.sample(min(len(g), per_year), random_state=seed))
                .reset_index(drop=True))


def process_event(row, save_waveform=True, snr_min=None):
    """Download -> pick reference vertical -> features. Returns a result dict."""
    rec = {c: np.nan for c in PROV_COLS + FEATURE_NAMES}
    for c in ('event_id', 'rounded_start', 'year', 'month', 'doy', 'hour',
              'num_stations', 'frac_su', 'mean_prob'):
        rec[c] = row[c]
    rec['rounded_start'] = str(row['rounded_start'])

    try:
        st = download_event(row, get_fdsn_client())
        st = clean_stream(st, require_3c=False, min_seconds=60.0)
        if st is None or len(st) == 0:
            rec['status'] = 'no_data'
            return rec

        t0 = UTCDateTime(pd.Timestamp(row['rounded_start']).to_pydatetime())
        tr, sta, snr, onset, diag = pick_reference_trace(
            st, t0, snr_min=(snr_min if snr_min is not None else SNR_MIN_DB))
        rec.update(diag)
        if tr is None:
            # No vertical cleared the STA/LTA + SNR gates: the catalog row has
            # no usable signal, so it contributes no features.
            rec['status'] = 'no_detection'
            return rec

        rec['ref_station'] = sta
        rec['snr_db'] = snr
        rec['onset'] = str(onset)
        rec['onset_offset_s'] = float(onset - t0)

        rec.update(extract_features(tr, pre_seconds=20.0))
        rec['status'] = 'ok'

        if save_waveform:
            w = tr.copy()
            w.detrend('demean')
            w.taper(0.05)
            w.filter('bandpass', freqmin=1.0, freqmax=20.0, corners=4, zerophase=True)
            np.savez_compressed(
                os.path.join(WAVEDIR, f"{row['event_id']}.npz"),
                data=w.data.astype(np.float32),
                fs=np.float32(w.stats.sampling_rate),
                station=str(sta),
                starttime=str(w.stats.starttime),
            )
    except Exception:
        rec['status'] = 'error'
        rec['error'] = traceback.format_exc(limit=1).strip().replace('\n', ' ')
    return rec


def append_row(rec, header_written):
    cols = PROV_COLS + FEATURE_NAMES
    row = {c: rec.get(c, np.nan) for c in cols}
    with _write_lock:
        pd.DataFrame([row]).to_csv(
            FEATCSV, mode='a', header=not header_written[0], index=False)
        header_written[0] = True
        st = rec.get('status', 'error')
        _counts[st] = _counts.get(st, 0) + 1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--per-year', type=int, default=200,
                    help='events sampled per year (default 200)')
    ap.add_argument('--workers', type=int, default=12,
                    help='parallel download threads (default 12)')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--snr-min', type=float, default=SNR_MIN_DB,
                    help=f'reject events below this SNR in dB (default {SNR_MIN_DB})')
    ap.add_argument('--limit', type=int, default=None,
                    help='cap total events, for a quick smoke test')
    ap.add_argument('--no-waveforms', action='store_true',
                    help='skip caching snippets (disables cross-correlation)')
    args = ap.parse_args()

    os.makedirs(WAVEDIR, exist_ok=True)

    print(f'Loading catalog: {CATALOG}')
    df = pd.read_parquet(CATALOG)
    pool = clean_su_pool(df)
    print(f'  total detections : {len(df):,}')
    print(f'  clean su pool    : {len(pool):,}')

    sample = stratified_sample(pool, args.per_year, seed=args.seed)
    if args.limit:
        sample = sample.head(args.limit)
    print(f'  sampled          : {len(sample):,}  ({args.per_year}/year)')

    done = set()
    header_written = [False]
    if os.path.exists(FEATCSV):
        try:
            prev = pd.read_csv(FEATCSV, usecols=['event_id'])
            done = set(prev['event_id'].astype(str))
            header_written[0] = True
            print(f'  already done     : {len(done):,} (resuming)')
        except Exception:
            pass

    todo = sample[~sample['event_id'].astype(str).isin(done)]
    print(f'  to process       : {len(todo):,}')
    if len(todo) == 0:
        print('Nothing to do.')
        return

    t_start = time.time()
    rows = [r for _, r in todo.iterrows()]
    n_done = 0

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(process_event, r, not args.no_waveforms, args.snr_min): r
                for r in rows}
        for fut in as_completed(futs):
            try:
                rec = fut.result()
            except Exception:
                rec = {'event_id': str(futs[fut]['event_id']), 'status': 'error'}
            append_row(rec, header_written)
            n_done += 1
            if n_done % 25 == 0 or n_done == len(rows):
                el = time.time() - t_start
                rate = n_done / el if el > 0 else 0
                eta = (len(rows) - n_done) / rate if rate > 0 else 0
                print(f'  [{n_done}/{len(rows)}] {rate:.1f} ev/s  '
                      f'eta {eta/60:.1f} min  ' +
                      ' '.join(f'{k}={v}' for k, v in sorted(_counts.items())),
                      flush=True)

    print(f'\nDone in {(time.time()-t_start)/60:.1f} min')
    print('  ' + '  '.join(f'{k}={v}' for k, v in sorted(_counts.items())))
    print(f'  features : {FEATCSV}')
    print(f'  waveforms: {WAVEDIR}')

    ok = pd.read_csv(FEATCSV)
    ok = ok[ok['status'] == 'ok']
    if len(ok):
        print(f'\nFeature coverage over {len(ok):,} ok events '
              f'(non-null %, median):')
        for c in FEATURE_NAMES:
            if c in ok.columns:
                v = pd.to_numeric(ok[c], errors='coerce')
                print(f'  {c:<28} {100*v.notna().mean():5.1f}%   {v.median():>10.3f}')


if __name__ == '__main__':
    main()
