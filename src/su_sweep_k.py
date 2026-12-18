#!/usr/bin/env python3
"""
Sweep the number of clusters k for the physical `su` feature space.

k=6 was inherited from the QuakeXNet-embedding work so the two could be
compared on equal terms. It was never selected. This script picks k on
evidence, and reports three different kinds of evidence because they fail in
different ways:

  separation   within- vs across-cluster waveform cross-correlation, against a
               label-permutation null. This is the only criterion that looks at
               the waveforms rather than at the feature vectors, so it is the
               one that can say a partition is *real* rather than merely tidy.
  silhouette   the usual internal compactness measure. Computed on the same
               standardised features the clustering used, so it is circular by
               construction — reported for continuity with the earlier work,
               not as evidence.
  stability    bootstrap-resample the events, re-cluster, and measure how much
               the partition survives (adjusted Rand index on shared events).
               This is what killed the embedding clustering: ~0.37 ARI flat
               across every k, far below the ~0.75 a reproducible partition
               needs. A feature space that is genuinely better should do better
               here too, and if it does not, that is worth knowing.

The pairwise cross-correlation is computed once and reused for every k, since
it depends only on the waveforms.

Usage
-----
  python su_sweep_k.py --k-range 2 12
  python su_sweep_k.py --k-range 2 12 --max-pairs 150000 --n-boot 20
"""

import argparse
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from su_crosscorr import (FEATCSV, FEATURE_COLS_SKIP, OUTDIR, load_waveforms,
                          pair_cc, separation_test)


def build_matrix(df, min_coverage=0.90):
    """Standardised feature matrix, dropping sparse features before rows."""
    cols = [c for c in df.columns if c not in FEATURE_COLS_SKIP]
    X = df[cols].apply(pd.to_numeric, errors='coerce')
    cov = X.notna().mean()
    sparse = sorted(cov[cov < min_coverage].index)
    if sparse:
        print('  dropping sparse feature(s): '
              + ', '.join(f'{c} ({100*cov[c]:.0f}%)' for c in sparse))
        cols = [c for c in cols if c not in sparse]
        X = X[cols]
    keep = X.notna().all(axis=1)
    ids = df.loc[keep, 'event_id'].astype(str).values
    Xs = StandardScaler().fit_transform(X[keep].values)
    print(f'  {len(ids):,} events x {len(cols)} features')
    return Xs, ids, cols


def ward(X, k):
    return AgglomerativeClustering(n_clusters=k, linkage='ward').fit_predict(X)


def bootstrap_stability(X, k, n_boot=20, seed=42):
    """
    Mean ARI between the full-data partition and partitions from bootstrap
    resamples, compared on the events the resample actually contains.
    """
    rng = np.random.RandomState(seed)
    base = ward(X, k)
    scores = []
    for _ in range(n_boot):
        idx = rng.choice(len(X), len(X), replace=True)
        uniq = np.unique(idx)
        if len(uniq) < k * 2:
            continue
        lab = ward(X[uniq], k)
        scores.append(adjusted_rand_score(base[uniq], lab))
    return float(np.mean(scores)) if scores else np.nan


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--features', default=FEATCSV)
    ap.add_argument('--k-range', nargs=2, type=int, default=[2, 12])
    ap.add_argument('--max-pairs', type=int, default=150000)
    ap.add_argument('--n-perm', type=int, default=500)
    ap.add_argument('--n-boot', type=int, default=20)
    ap.add_argument('--out', default=os.path.join(OUTDIR, 'k_sweep'))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    df = pd.read_csv(args.features)
    df = df[df['status'] == 'ok'].copy()
    df['event_id'] = df['event_id'].astype(str)
    print(f'Feature table: {len(df):,} ok events')

    X, ids, cols = build_matrix(df)

    wav = load_waveforms(ids)
    keep = np.array([e in wav for e in ids])
    X, ids = X[keep], ids[keep]
    print(f'  with cached waveforms: {len(ids):,}')

    # Computed once — the correlations do not depend on k.
    print(f'\nCorrelating up to {args.max_pairs:,} pairs (once, reused for every k)...')
    cc = pair_cc(wav, list(ids), max_pairs=args.max_pairs)
    cc.to_csv(os.path.join(args.out, 'pair_cc.csv'), index=False)
    print(f'  {len(cc):,} pairs')

    rows = []
    for k in range(args.k_range[0], args.k_range[1] + 1):
        lab = ward(X, k)
        labels = dict(zip(ids, lab))
        sizes = np.bincount(lab)
        r = {'k': k,
             'min_cluster': int(sizes.min()),
             'max_cluster': int(sizes.max()),
             'silhouette': float(silhouette_score(X, lab)),
             'stability_ari': bootstrap_stability(X, k, n_boot=args.n_boot)}
        for col in ('cc_waveform', 'cc_envelope'):
            st = separation_test(cc, labels, col, n_perm=args.n_perm)
            if st:
                r[f'{col}_sep'] = st['separation']
                r[f'{col}_z'] = st['z']
                r[f'{col}_p'] = st['p_value']
        rows.append(r)
        print(f"  k={k:>2}  sep_wf={r.get('cc_waveform_sep', np.nan):+.4f} "
              f"(z={r.get('cc_waveform_z', np.nan):5.1f})  "
              f"sep_env={r.get('cc_envelope_sep', np.nan):+.4f}  "
              f"sil={r['silhouette']:.3f}  stab={r['stability_ari']:.3f}  "
              f"sizes {r['min_cluster']}-{r['max_cluster']}", flush=True)

    out = pd.DataFrame(rows)
    path = os.path.join(args.out, 'k_sweep.csv')
    out.to_csv(path, index=False)

    print('\n' + '=' * 78)
    print(out.to_string(index=False, float_format=lambda v: f'{v:.4f}'))
    print('=' * 78)

    best_sep = out.loc[out['cc_waveform_sep'].idxmax()]
    best_stab = out.loc[out['stability_ari'].idxmax()]
    print(f"\nbest separation : k={int(best_sep['k'])} "
          f"({best_sep['cc_waveform_sep']:+.4f})")
    print(f"best stability  : k={int(best_stab['k'])} "
          f"({best_stab['stability_ari']:.3f})")
    print(f"\nWrote {path}")


if __name__ == '__main__':
    main()
