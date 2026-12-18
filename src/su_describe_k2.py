#!/usr/bin/env python3
"""
Describe the k=2 partition of the physical `su` feature space.

The k-sweep picked k=2 on three independent criteria (separation, silhouette,
stability). This says *what the two clusters are*: which features split them,
how big the split is in each feature, and whether the split lines up with
metadata that was deliberately kept out of the clustering (season, year,
station count, SNR). Those last are the interesting check — if the two
clusters are really just "well-recorded" vs "poorly-recorded", the metadata
will say so.
"""
import os
import sys

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su_crosscorr import (FEATCSV, FEATURE_COLS_SKIP, OUTDIR, load_waveforms,
                          pair_cc, separation_test)

OUT = os.path.join(OUTDIR, 'k2_profile')
os.makedirs(OUT, exist_ok=True)

df = pd.read_csv(FEATCSV)
df = df[df['status'] == 'ok'].copy()
df['event_id'] = df['event_id'].astype(str)

cols = [c for c in df.columns if c not in FEATURE_COLS_SKIP]
X = df[cols].apply(pd.to_numeric, errors='coerce')
cov = X.notna().mean()
sparse = sorted(cov[cov < 0.90].index)
cols = [c for c in cols if c not in sparse]
X = X[cols]
keep = X.notna().all(axis=1)
sub = df[keep].copy()
Xs = StandardScaler().fit_transform(X[keep].values)

wav = load_waveforms(sub['event_id'].values)
has = sub['event_id'].isin(wav).values
print(f'{keep.sum():,} events x {len(cols)} features; '
      f'{has.sum():,} with cached waveforms')

lab = AgglomerativeClustering(n_clusters=2, linkage='ward').fit_predict(Xs)
sub['cluster'] = lab
n0, n1 = (lab == 0).sum(), (lab == 1).sum()
print(f'\ncluster sizes: A={n0}  B={n1}')

# Which features separate them, by standardised mean difference.
rows = []
for j, c in enumerate(cols):
    a, b = Xs[lab == 0, j], Xs[lab == 1, j]
    sd = np.sqrt((a.var() + b.var()) / 2)
    rows.append({'feature': c,
                 'A_median': np.median(X[keep][c].values[lab == 0]),
                 'B_median': np.median(X[keep][c].values[lab == 1]),
                 'cohens_d': (b.mean() - a.mean()) / sd if sd else np.nan})
prof = pd.DataFrame(rows)
prof['abs_d'] = prof['cohens_d'].abs()
prof = prof.sort_values('abs_d', ascending=False)
prof.to_csv(os.path.join(OUT, 'feature_profile.csv'), index=False)

print('\nFeatures ranked by separation (B relative to A):')
print(prof.drop(columns='abs_d').to_string(
    index=False, float_format=lambda v: f'{v:10.3f}'))

# Metadata that was NOT clustered on -- the contamination check.
print('\nMetadata not used in clustering (leak check):')
meta = ['num_stations', 'snr_db', 'n_agree', 'onset_spread_s',
        'mean_prob', 'frac_su', 'year', 'month', 'hour']
mrows = []
for c in meta:
    v = pd.to_numeric(sub[c], errors='coerce')
    a, b = v[lab == 0].dropna(), v[lab == 1].dropna()
    if len(a) < 10 or len(b) < 10:
        continue
    sd = np.sqrt((a.var() + b.var()) / 2)
    mrows.append({'metadata': c, 'A_median': a.median(), 'B_median': b.median(),
                  'cohens_d': (b.mean() - a.mean()) / sd if sd else np.nan})
mp = pd.DataFrame(mrows)
mp.to_csv(os.path.join(OUT, 'metadata_profile.csv'), index=False)
print(mp.to_string(index=False, float_format=lambda v: f'{v:10.3f}'))

# Seasonal split, as fraction of each cluster.
ct = pd.crosstab(pd.to_numeric(sub['month'], errors='coerce'), sub['cluster'],
                 normalize='columns') * 100
ct.columns = ['A_pct', 'B_pct']
ct.to_csv(os.path.join(OUT, 'month_profile.csv'))
print('\nMonth distribution (% of each cluster):')
print(ct.to_string(float_format=lambda v: f'{v:6.1f}'))

# Stacked envelopes -- what the two actually look like.
from scipy.signal import hilbert
stacks = {}
for cl in (0, 1):
    ids = sub.loc[sub['cluster'] == cl, 'event_id']
    env = []
    for e in ids:
        if e not in wav:
            continue
        seg, fs = wav[e]
        a = np.abs(hilbert(seg - seg.mean()))
        n = int(fs * 20)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)
        m = a.max()
        if m > 0:
            env.append(a / m)
    stacks[cl] = np.median(np.array(env), axis=0) if env else None
    print(f'  cluster {"AB"[cl]}: stacked {len(env)} envelopes')

np.savez(os.path.join(OUT, 'stacked_envelopes.npz'),
         A=stacks[0], B=stacks[1])

sub[['event_id', 'rounded_start', 'year', 'month', 'cluster']].to_csv(
    os.path.join(OUT, 'labels.csv'), index=False)
print(f'\nWrote {OUT}')
