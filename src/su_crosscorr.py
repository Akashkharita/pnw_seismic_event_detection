#!/usr/bin/env python3
"""
Waveform cross-correlation validation for Mount Rainier `su` clusters.

This is the decisive test flagged in temp_draft_su_clustering.md. A clustering
is only meaningful if events placed in the same cluster actually look alike.
So: correlate every pair of events, then ask whether within-cluster similarity
exceeds across-cluster similarity by more than chance.

Two similarity measures are computed for each pair, because Rainier surface
events are not all of one kind:

  cc_waveform  max normalised cross-correlation of the bandpassed traces over
               a lag search. This is the Allstadt & Malone (2014) measure and
               it is the right one for repeating stick-slip icequakes, which
               share a source and a path and so share a waveform.
  cc_envelope  the same on the smoothed envelopes. Emergent events (rockfall,
               debris flow) have no repeatable phase structure but do have a
               repeatable shape, so waveform CC alone would call two similar
               rockfalls dissimilar.

Labels are supplied by whichever clustering is under test, so the same script
scores the old QuakeXNet-embedding partition and the new physical-feature one
and the two are directly comparable.

No location information is used.

Usage
-----
  # cluster in the physical feature space, then validate by CC
  python su_crosscorr.py --cluster-features --k 6

  # score the existing embedding-based k=6 labels instead
  python su_crosscorr.py --labels ../data/su_clustering_hierarchical/su_cluster_assignments_k6.csv

Interpretation
--------------
The separation statistic is the difference between mean within-cluster and
mean across-cluster CC, with a permutation p-value from shuffling the labels.
A partition that carries source information gives a clearly positive
separation. One that does not gives ~0 regardless of how good its internal
clustering metrics looked.
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
from scipy.signal import correlate, hilbert

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

HERE = os.path.dirname(os.path.abspath(__file__))
OUTDIR = os.path.join(HERE, '..', 'data', 'su_features')
WAVEDIR = os.path.join(OUTDIR, 'waveforms')
FEATCSV = os.path.join(OUTDIR, 'su_features.csv')

CC_PRE = 2.0        # seconds before onset in the correlation window
CC_POST = 20.0      # seconds after onset
MAX_LAG_SEC = 5.0   # lag search half-width
PRE_SECONDS = 20.0  # lead-in carried by the cached traces

# Everything that is not a waveform-shape measurement. The detectability
# columns (n_vertical, n_cand, n_agree, onset_spread_s, snr_db, num_stations)
# matter most: they describe how well an event was *recorded*, not what it was,
# and letting them into the feature set reproduces the exact failure of the
# embedding work, where the only strong cluster separator turned out to be
# num_stations.
FEATURE_COLS_SKIP = {'event_id', 'rounded_start', 'year', 'month', 'doy', 'hour',
                     'num_stations', 'frac_su', 'mean_prob', 'ref_station',
                     'snr_db', 'onset', 'onset_offset_s', 'status', 'error',
                     'n_vertical', 'n_cand', 'n_agree', 'onset_spread_s'}


def load_waveforms(event_ids, wavedir=WAVEDIR):
    """Load cached snippets and cut each to the same onset-aligned window."""
    out = {}
    for eid in event_ids:
        path = os.path.join(wavedir, f'{eid}.npz')
        if not os.path.exists(path):
            continue
        try:
            z = np.load(path, allow_pickle=True)
            data = z['data'].astype(np.float64)
            fs = float(z['fs'])
            i0 = int((PRE_SECONDS - CC_PRE) * fs)
            i1 = int((PRE_SECONDS + CC_POST) * fs)
            seg = data[max(0, i0):min(len(data), i1)]
            if seg.size < int(fs * 2) or not np.isfinite(seg).all():
                continue
            if np.allclose(seg, 0):
                continue
            out[eid] = (seg, fs)
        except Exception:
            continue
    return out


def _norm(x):
    x = x - x.mean()
    n = np.linalg.norm(x)
    return x / n if n > 0 else None


def max_cc(a, b, max_lag):
    """Max normalised cross-correlation of two equal-length signals over lags."""
    a, b = _norm(a), _norm(b)
    if a is None or b is None:
        return np.nan
    c = correlate(a, b, mode='full')
    mid = len(a) - 1
    lo, hi = max(0, mid - max_lag), min(len(c), mid + max_lag + 1)
    return float(np.max(np.abs(c[lo:hi])))


def envelope(x, fs, smooth_sec=0.5):
    e = np.abs(hilbert(x))
    n = max(1, int(smooth_sec * fs))
    if n > 1:
        e = np.convolve(e, np.ones(n) / n, mode='same')
    return e


def pair_cc(wav, ids, max_pairs=200000, seed=42):
    """
    Cross-correlate pairs of events. All pairs when that is affordable,
    otherwise a random subsample — the statistics below only need an unbiased
    sample of pairs, not every one.
    """
    rng = np.random.RandomState(seed)
    n = len(ids)
    all_pairs = n * (n - 1) // 2
    if all_pairs <= max_pairs:
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
    else:
        seen = set()
        while len(seen) < max_pairs:
            i, j = rng.randint(0, n, 2)
            if i != j:
                seen.add((min(i, j), max(i, j)))
        pairs = sorted(seen)

    # Pre-trim everything to a common length and pre-compute envelopes.
    L = min(len(wav[e][0]) for e in ids)
    fs = wav[ids[0]][1]
    sig = {e: wav[e][0][:L] for e in ids}
    env = {e: envelope(sig[e], fs)[:L] for e in ids}
    max_lag = int(MAX_LAG_SEC * fs)

    rows = []
    for k, (i, j) in enumerate(pairs):
        a, b = ids[i], ids[j]
        rows.append((a, b,
                     max_cc(sig[a], sig[b], max_lag),
                     max_cc(env[a], env[b], max_lag)))
        if (k + 1) % 20000 == 0:
            print(f'    {k+1:,}/{len(pairs):,} pairs', flush=True)
    return pd.DataFrame(rows, columns=['event_a', 'event_b', 'cc_waveform', 'cc_envelope'])


def separation_test(cc_df, labels, col, n_perm=1000, seed=42):
    """
    Mean within-cluster CC minus mean across-cluster CC, with a permutation
    p-value from shuffling the cluster labels across events.

    Shuffling labels (not pairs) is what keeps the null honest: it preserves
    the cluster size distribution and the pair structure, so the only thing
    destroyed is the association between label and waveform.
    """
    a = cc_df['event_a'].map(labels)
    b = cc_df['event_b'].map(labels)
    v = pd.to_numeric(cc_df[col], errors='coerce')
    ok = a.notna() & b.notna() & v.notna()
    a, b, v = a[ok].values, b[ok].values, v[ok].values
    if len(v) < 100:
        return None

    within = a == b
    if within.sum() < 10 or (~within).sum() < 10:
        return None
    obs = v[within].mean() - v[~within].mean()

    eids = sorted(set(cc_df.loc[ok, 'event_a']) | set(cc_df.loc[ok, 'event_b']))
    lab_arr = np.array([labels[e] for e in eids])
    idx = {e: i for i, e in enumerate(eids)}
    ia = cc_df.loc[ok, 'event_a'].map(idx).values
    ib = cc_df.loc[ok, 'event_b'].map(idx).values

    rng = np.random.RandomState(seed)
    null = np.empty(n_perm)
    for p in range(n_perm):
        perm = rng.permutation(lab_arr)
        w = perm[ia] == perm[ib]
        null[p] = v[w].mean() - v[~w].mean() if w.any() and (~w).any() else 0.0

    return {
        'measure': col,
        'n_pairs': int(len(v)),
        'n_within': int(within.sum()),
        'mean_within': float(v[within].mean()),
        'mean_across': float(v[~within].mean()),
        'separation': float(obs),
        'null_mean': float(null.mean()),
        'null_std': float(null.std()),
        'z': float((obs - null.mean()) / null.std()) if null.std() > 0 else np.nan,
        'p_value': float((np.sum(null >= obs) + 1) / (n_perm + 1)),
    }


def cluster_on_features(df, k, seed=42):
    """Ward clustering on standardised physical features."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.preprocessing import StandardScaler

    cols = [c for c in df.columns if c not in FEATURE_COLS_SKIP]
    X = df[cols].apply(pd.to_numeric, errors='coerce')

    # Drop sparse features before dropping rows. `coda_decay_rate` needs more
    # than a second of above-threshold decay and so is missing for short
    # events; keeping it would silently halve the sample (2,871 -> 1,599) and,
    # worse, bias it toward long events — the opposite of what we want when
    # event duration is one of the things being clustered on.
    cov = X.notna().mean()
    sparse = sorted(cov[cov < 0.90].index)
    if sparse:
        print(f'  dropping {len(sparse)} feature(s) with <90% coverage: '
              + ', '.join(f'{c} ({100*cov[c]:.0f}%)' for c in sparse))
        cols = [c for c in cols if c not in sparse]
        X = X[cols]

    keep = X.notna().all(axis=1)
    X, ids = X[keep], df.loc[keep, 'event_id'].astype(str).values
    if len(X) < k * 2:
        raise SystemExit(f'Only {len(X)} events with complete features — need more.')
    Xs = StandardScaler().fit_transform(X.values)
    lab = AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(Xs)
    print(f'  clustered {len(ids):,} events on {len(cols)} features into k={k}')
    print('  sizes:', dict(zip(*np.unique(lab, return_counts=True))))
    return dict(zip(ids, lab)), cols


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default=FEATCSV)
    ap.add_argument('--labels', default=None,
                    help='CSV with event_id + cluster columns to score instead')
    ap.add_argument('--cluster-features', action='store_true',
                    help='cluster on the physical features and score that')
    ap.add_argument('--k', type=int, default=6)
    ap.add_argument('--max-pairs', type=int, default=200000)
    ap.add_argument('--n-perm', type=int, default=1000)
    ap.add_argument('--out', default=os.path.join(OUTDIR, 'crosscorr'))
    ap.add_argument('--restrict-to', default=None,
                    help='CSV of event_ids to restrict to, so two labellings '
                         'can be scored on exactly the same events')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.features)
    df = df[df['status'] == 'ok'].copy()
    df['event_id'] = df['event_id'].astype(str)
    print(f'Feature table: {len(df):,} ok events')

    if args.restrict_to:
        r = pd.read_csv(args.restrict_to)
        rid = set(r[('event_id' if 'event_id' in r.columns else r.columns[0])].astype(str))
        df = df[df['event_id'].isin(rid)]
        print(f'Restricted to {args.restrict_to}: {len(df):,} events')

    if args.labels:
        lab_df = pd.read_csv(args.labels)
        idc = 'event_id' if 'event_id' in lab_df.columns else lab_df.columns[0]
        cc_col = next((c for c in lab_df.columns
                       if c.lower() in ('cluster', 'label', 'cluster_k6')), None)
        if cc_col is None:
            raise SystemExit(f'No cluster column in {args.labels}: {list(lab_df.columns)}')
        labels = dict(zip(lab_df[idc].astype(str), lab_df[cc_col]))
        source = os.path.basename(args.labels)
    elif args.cluster_features:
        labels, _ = cluster_on_features(df, args.k)
        source = f'physical-features-ward-k{args.k}'
    else:
        raise SystemExit('Pass --cluster-features or --labels.')

    ids = [e for e in df['event_id'] if e in labels]
    print(f'Events with labels: {len(ids):,}')

    wav = load_waveforms(ids)
    ids = [e for e in ids if e in wav]
    print(f'Events with cached waveforms: {len(ids):,}')
    if len(ids) < 20:
        raise SystemExit('Too few cached waveforms — run run_su_features.py first.')

    n_lab = len({labels[e] for e in ids})
    print(f'Clusters represented: {n_lab}')

    print('Correlating pairs...')
    cc = pair_cc(wav, ids, max_pairs=args.max_pairs)
    cc_path = os.path.join(args.out, 'pair_cc.csv')
    cc.to_csv(cc_path, index=False)
    print(f'  wrote {len(cc):,} pairs -> {cc_path}')

    print(f'\nSeparation test ({source}, {args.n_perm} permutations)')
    print('=' * 72)
    results = []
    for col in ('cc_waveform', 'cc_envelope'):
        r = separation_test(cc, labels, col, n_perm=args.n_perm)
        if r is None:
            print(f'  {col}: not enough pairs')
            continue
        r['labels'] = source
        results.append(r)
        print(f"  {col}")
        print(f"    pairs                {r['n_pairs']:,} ({r['n_within']:,} within-cluster)")
        print(f"    mean CC within       {r['mean_within']:.4f}")
        print(f"    mean CC across       {r['mean_across']:.4f}")
        print(f"    separation           {r['separation']:+.4f}")
        print(f"    permutation null     {r['null_mean']:+.4f} +/- {r['null_std']:.4f}")
        print(f"    z                    {r['z']:+.2f}")
        print(f"    p                    {r['p_value']:.4f}")
        verdict = ('CARRIES source information' if r['p_value'] < 0.05 and r['separation'] > 0
                   else 'NO source information beyond chance')
        print(f"    -> {verdict}\n")

    if results:
        rp = os.path.join(args.out, 'separation_results.csv')
        pd.DataFrame(results).to_csv(rp, index=False)
        print(f'Wrote {rp}')


if __name__ == '__main__':
    main()
