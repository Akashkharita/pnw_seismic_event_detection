#!/usr/bin/env python3
"""
Context for the k=2 `su` partition: what the two clusters look like, where and
when they happen, and whether the split is really a recording-station artifact.

The k=2 split found by su_describe_k2.py is driven entirely by spectral
features (Cohen's d 2.0-3.7 on centroid, rolloff, peak frequency) while
envelope-shape features barely move. A purely spectral split has two boring
explanations that must be ruled out before it can be called a source
difference:

  station / instrument  No instrument response is removed anywhere in this
                        pipeline, and Rainier mixes short-period
                        (EHZ) and broadband (HHZ/BHZ) sensors. A sensor's own
                        corner frequency would split events spectrally no
                        matter what the sources were. The test is whether both
                        clusters appear *within* each station.
  path / distance       High frequencies attenuate with distance, so a far
                        population looks low-frequency regardless of source.
                        Tested against enveloc distance-from-summit, on the
                        subset that has locations.

Outputs go to data/su_features/k2_context/.
"""
import json
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.signal import welch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from su_crosscorr import (FEATCSV, MAX_LAG_SEC, OUTDIR, envelope,
                          load_waveforms, max_cc)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(OUTDIR, 'k2_context')
LABELS = os.path.join(OUTDIR, 'k2_profile', 'labels.csv')
LOCCSV = os.path.join(HERE, '..', 'data', 'catalog_output', 'enveloc_located_all.csv')
os.makedirs(OUT, exist_ok=True)

# Validated two-slot categorical palette (dataviz skill, light surface).
CA, CB = '#2a78d6', '#eb6834'
NAME = {0: 'A  low-frequency', 1: 'B  high-frequency'}
COL = {0: CA, 1: CB}

plt.rcParams.update({'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True,
                     'grid.alpha': 0.25, 'figure.facecolor': 'white'})


def banner(t):
    print('\n' + '=' * 78 + f'\n {t}\n' + '=' * 78)


# ---------------------------------------------------------------- load
lab = pd.read_csv(LABELS, dtype={'event_id': str})
feat = pd.read_csv(FEATCSV, dtype={'event_id': str})
df = lab.merge(feat.drop(columns=[c for c in ('rounded_start', 'year', 'month')
                                  if c in feat.columns]), on='event_id')
wav = load_waveforms(df['event_id'].values)
df['has_wav'] = df['event_id'].isin(wav)
print(f'{len(df):,} labelled events, {df.has_wav.sum():,} with cached waveforms')
print(df.groupby('cluster').size().rename('n').to_string())


# ------------------------------------------------- representative waveforms
def medoids(ids, n_want=4, n_peers=150, seed=0):
    """Events with the highest mean CC to a random sample of cluster peers."""
    rng = np.random.RandomState(seed)
    ids = [e for e in ids if e in wav]
    if len(ids) < 10:
        return []
    L = min(len(wav[e][0]) for e in ids)
    sig = {e: wav[e][0][:L] for e in ids}
    lag = int(MAX_LAG_SEC * wav[ids[0]][1])
    peers = list(rng.choice(ids, size=min(n_peers, len(ids)), replace=False))
    score = []
    for e in ids:
        cc = [max_cc(sig[e], sig[p], lag) for p in peers if p != e]
        score.append((np.nanmean(cc), e))
    score.sort(reverse=True)
    return [(e, s) for s, e in score[:n_want]]

banner('Representative (CC-medoid) events')
CACHE = os.path.join(OUT, 'medoids.json')
cache = json.load(open(CACHE)) if os.path.exists(CACHE) else {}
reps = {}
for cl in (0, 1):
    if str(cl) in cache:
        reps[cl] = [(e, s) for e, s in cache[str(cl)]]
    else:
        reps[cl] = medoids(df.loc[df.cluster == cl, 'event_id'].values)
    for e, s in reps[cl]:
        r = df.loc[df.event_id == e].iloc[0]
        print(f'  {NAME[cl]:20s} {e}  mean_cc={s:.3f}  sta={r.ref_station}  '
              f'{str(r.rounded_start)[:16]}  peak={r.peak_freq_hz:.1f} Hz  '
              f'dur={r.duration_s:.1f} s')

json.dump({str(c): [[e, float(s)] for e, s in reps[c]] for c in reps},
          open(CACHE, 'w'))

nrow = max(len(reps[0]), len(reps[1]))
fig, axes = plt.subplots(nrow, 2, figsize=(11, 1.55 * nrow + 1.1), sharex=True)
for cl in (0, 1):
    for i in range(nrow):
        ax = axes[i, cl]
        if i >= len(reps[cl]):
            ax.axis('off')
            continue
        e, s = reps[cl][i]
        seg, fs = wav[e]
        t = np.arange(len(seg)) / fs - 2.0          # CC_PRE = 2 s before onset
        y = seg - seg.mean()
        y = y / np.abs(y).max()
        ax.plot(t, y, lw=0.6, color=COL[cl])
        r = df.loc[df.event_id == e].iloc[0]
        ax.text(0.012, 0.93, f'{e}   {r.ref_station}   {str(r.rounded_start)[:10]}',
                transform=ax.transAxes, va='top', fontsize=7.5, color='#3d3d38')
        ax.text(0.988, 0.93, f'peak {r.peak_freq_hz:.1f} Hz   dur {r.duration_s:.1f} s   '
                f'cc̄ {s:.2f}', transform=ax.transAxes, va='top', ha='right',
                fontsize=7.5, color='#3d3d38')
        ax.set_yticks([])
        ax.set_ylim(-1.25, 1.25)
        if i == 0:
            ax.set_title(f'Cluster {NAME[cl]}   (n={int((df.cluster == cl).sum()):,})',
                         color=COL[cl], fontweight='bold', fontsize=10.5)
        if i == nrow - 1:
            ax.set_xlabel('seconds from detected onset')
fig.suptitle('Most representative su waveforms per cluster — highest mean cross-correlation '
             'to cluster peers\nvertical component, bandpass 1-20 Hz, amplitude-normalised; onset pick at t = 0',
             fontsize=10.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.965])
fig.savefig(os.path.join(OUT, 'k2_representative_waveforms.png'), dpi=160)
plt.close(fig)


# ------------------------------------------------------------- station test
banner('Recording station vs cluster  (the instrument/site confound)')
ct = pd.crosstab(df['ref_station'], df['cluster'])
ct.columns = ['A', 'B']
ct['n'] = ct.A + ct.B
ct['B_pct'] = 100 * ct.B / ct.n
ct = ct.sort_values('n', ascending=False)
big = ct[ct.n >= 40]
print(big.to_string(float_format=lambda v: f'{v:6.1f}'))

chi2, p_chi, dof, _ = stats.chi2_contingency(ct[['A', 'B']].values)
cramer = np.sqrt(chi2 / (len(df) * min(1, len(ct) - 1)))
print(f'\nchi2={chi2:.1f}  dof={dof}  p={p_chi:.2g}  Cramer V={cramer:.3f}')
print(f'B fraction overall {100 * (df.cluster == 1).mean():.1f}% ; '
      f'across stations with n>=40 it ranges '
      f'{big.B_pct.min():.1f}-{big.B_pct.max():.1f}%')
print(f'stations with n>=40 that contain BOTH clusters: '
      f'{int(((big.A >= 3) & (big.B >= 3)).sum())}/{len(big)}')

# Does the spectral split survive *inside* a single station?
print('\nWithin-station spectral separation (Cohen\'s d on spec_centroid_hz):')
rows = []
for sta, g in df.groupby('ref_station'):
    a = g.loc[g.cluster == 0, 'spec_centroid_hz'].dropna()
    b = g.loc[g.cluster == 1, 'spec_centroid_hz'].dropna()
    if len(a) >= 10 and len(b) >= 10:
        sd = np.sqrt((a.var() + b.var()) / 2)
        rows.append({'station': sta, 'nA': len(a), 'nB': len(b),
                     'A_centroid': a.median(), 'B_centroid': b.median(),
                     'cohens_d': (b.mean() - a.mean()) / sd})
ws = pd.DataFrame(rows).sort_values('nB', ascending=False)
print(ws.to_string(index=False, float_format=lambda v: f'{v:8.2f}'))
ws.to_csv(os.path.join(OUT, 'within_station_separation.csv'), index=False)
ct.to_csv(os.path.join(OUT, 'station_crosstab.csv'))


# -------------------------------------------------------------- seasonality
banner('Seasonality')
month = pd.crosstab(df['month'], df['cluster'], normalize='columns') * 100
month.columns = ['A_pct', 'B_pct']
print(month.to_string(float_format=lambda v: f'{v:6.1f}'))

obs = stats.chi2_contingency(pd.crosstab(df['month'], df['cluster']).values)[0]
rng = np.random.RandomState(7)
null = []
lb = df['cluster'].values.copy()
for _ in range(2000):
    rng.shuffle(lb)
    null.append(stats.chi2_contingency(
        pd.crosstab(df['month'], lb).values)[0])
null = np.array(null)
p_season = (1 + (null >= obs).sum()) / (1 + len(null))
print(f'\nmonth x cluster chi2 = {obs:.1f}   permutation p = {p_season:.4f}   '
      f'null mean {null.mean():.1f} sd {null.std():.1f}   '
      f'z = {(obs - null.mean()) / null.std():.1f}')

melt = df['month'].isin([7, 8, 9])
tab = pd.crosstab(melt, df['cluster'])
orr, p_melt = stats.fisher_exact(tab.values)
print(f'Jul-Sep share: A {100 * melt[df.cluster == 0].mean():.1f}%  '
      f'B {100 * melt[df.cluster == 1].mean():.1f}%  '
      f'odds ratio {1 / orr:.2f}  Fisher p = {p_melt:.2g}')


# ----------------------------------------------------------------- location
banner('Location  (enveloc subset only)')
loc = pd.read_csv(LOCCSV, dtype={'event_id': str})
m = df.merge(loc[['event_id', 'enveloc_latitude', 'enveloc_longitude',
                  'dist_from_summit_km']], on='event_id', how='inner')
print(f'{len(m):,}/{len(df):,} ({100 * len(m) / len(df):.0f}%) of labelled events '
      f'have an enveloc location')
print(m.groupby('cluster')['dist_from_summit_km'].describe()
      [['count', '25%', '50%', '75%']].to_string(float_format=lambda v: f'{v:8.2f}'))
da = m.loc[m.cluster == 0, 'dist_from_summit_km'].dropna()
db = m.loc[m.cluster == 1, 'dist_from_summit_km'].dropna()
u, p_dist = stats.mannwhitneyu(da, db)
sd = np.sqrt((da.var() + db.var()) / 2)
print(f'\ndistance from summit: A med {da.median():.2f} km, B med {db.median():.2f} km   '
      f'P(A>B) = {u / (len(da) * len(db)):.3f}   Cohen d = {(db.mean() - da.mean()) / sd:+.2f}   '
      f'p = {p_dist:.2g}')
r, p_r = stats.spearmanr(m['dist_from_summit_km'], m['spec_centroid_hz'],
                         nan_policy='omit')
print(f'distance vs spectral centroid (attenuation check): Spearman rho = {r:+.3f}  p = {p_r:.2g}')
m[['event_id', 'cluster', 'enveloc_latitude', 'enveloc_longitude',
   'dist_from_summit_km']].to_csv(os.path.join(OUT, 'located_labels.csv'), index=False)


# ------------------------------------------------------------- context figure
fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))

# (a) median spectra -- what "low" and "high frequency" actually mean
axp = ax[0, 0]
for cl in (0, 1):
    P = []
    for e in df.loc[(df.cluster == cl) & df.has_wav, 'event_id']:
        seg, fs = wav[e]
        f, p = welch(seg - seg.mean(), fs=fs, nperseg=min(512, len(seg)))
        s = p.sum()
        if s > 0:
            P.append(p / s)
    P = np.array(P)
    med = np.median(P, axis=0)
    lo, hi = np.percentile(P, [25, 75], axis=0)
    axp.fill_between(f, lo, hi, color=COL[cl], alpha=0.18, lw=0)
    axp.plot(f, med, color=COL[cl], lw=2, label=f'{NAME[cl]}  (n={len(P):,})')
    j = np.argmax(med * (f > 0.5))
    axp.annotate(NAME[cl].split()[0], (f[j], med[j]), color=COL[cl],
                 fontweight='bold', xytext=(4, 6), textcoords='offset points')
axp.set_xscale('log')
axp.set_yscale('log')
axp.set_xlim(1, 20)
axp.set_xlabel('frequency (Hz)')
axp.set_ylabel('normalised power')
axp.set_title('(a) Median power spectrum, IQR shaded\naxis clipped to the 1-20 Hz band the cached traces were filtered to',
              loc='left', fontweight='bold', fontsize=9.5)
axp.legend(frameon=False, fontsize=8, loc='lower left')

# (b) stacked envelopes -- the shape question
axe = ax[0, 1]
for cl in (0, 1):
    E = []
    for e in df.loc[(df.cluster == cl) & df.has_wav, 'event_id']:
        seg, fs = wav[e]
        a = envelope(seg - seg.mean(), fs)
        n = int(fs * 20)
        a = np.interp(np.linspace(0, len(a) - 1, n), np.arange(len(a)), a)
        if a.max() > 0:
            E.append(a / a.max())
    E = np.array(E)
    t = np.linspace(-2, 18, E.shape[1])
    lo, hi = np.percentile(E, [25, 75], axis=0)
    axe.fill_between(t, lo, hi, color=COL[cl], alpha=0.18, lw=0)
    axe.plot(t, np.median(E, axis=0), color=COL[cl], lw=2, label=NAME[cl])
    axe.annotate(NAME[cl].split()[0], (t[np.argmax(np.median(E, axis=0))] + 1.5,
                 0.85 - 0.12 * cl), color=COL[cl], fontweight='bold')
axe.set_xlabel('seconds from detected onset')
axe.set_ylabel('normalised envelope')
axe.set_title('(b) Median envelope, IQR shaded\nB decays faster, but the IQRs overlap '
              'through the whole window', loc='left', fontweight='bold', fontsize=9.5)
axe.legend(frameon=False, fontsize=8)

# (c) seasonality
axs = ax[1, 0]
mm = np.arange(1, 13)
w = 0.4
axs.bar(mm - w / 2, month['A_pct'].reindex(mm).values, w, color=CA, label=NAME[0])
axs.bar(mm + w / 2, month['B_pct'].reindex(mm).values, w, color=CB, label=NAME[1])
axs.set_xticks(mm)
axs.set_xticklabels(list('JFMAMJJASOND'))
axs.set_ylabel('% of cluster')
axs.set_title(f'(c) Month of year — permutation p = {p_season:.3f}',
              loc='left', fontweight='bold')
axs.legend(frameon=False, fontsize=8)

# (d) distance from summit
axd = ax[1, 1]
for cl, d in ((0, da), (1, db)):
    x = np.sort(d.values)
    axd.step(x, np.arange(1, len(x) + 1) / len(x), color=COL[cl], lw=2,
             label=f'{NAME[cl]}  (n={len(x)})')
axd.set_xlim(0, np.nanpercentile(m['dist_from_summit_km'], 98))
axd.set_xlabel('distance from summit (km)')
axd.set_ylabel('cumulative fraction')
axd.set_title(f'(d) Located subset only ({len(m)}/{len(df)}) — P(A>B) = '
              f'{u / (len(da) * len(db)):.2f}', loc='left', fontweight='bold')
axd.legend(frameon=False, fontsize=8)

fig.suptitle('Mount Rainier su clusters: what separates them, and what does not',
             fontsize=11.5, y=0.995)
fig.tight_layout(rect=[0, 0, 1, 0.96])
fig.savefig(os.path.join(OUT, 'k2_context.png'), dpi=160)
plt.close(fig)

# ------------------------------------------------------- station bar figure
fig, axb = plt.subplots(figsize=(10, 4.2))
b = big.sort_values('B_pct')
y = np.arange(len(b))
axb.barh(y, b.B_pct.values, color=CB, height=0.62)
axb.axvline(100 * (df.cluster == 1).mean(), color='#3d3d38', ls='--', lw=1.4)
axb.text(100 * (df.cluster == 1).mean() + 0.6, len(b) - 0.6,
         f'overall {100 * (df.cluster == 1).mean():.1f}%', fontsize=8, color='#3d3d38')
for i, (sta, row) in enumerate(b.iterrows()):
    axb.text(row.B_pct + 0.5, i, f'{row.B_pct:.0f}%  (n={int(row.n)})',
             va='center', fontsize=7.5, color='#3d3d38')
axb.set_yticks(y)
axb.set_yticklabels(b.index)
axb.set_xlabel('% of that station\'s events in cluster B (high-frequency)')
axb.set_title('Cluster B share by recording station — stations with n ≥ 40\n'
              'a station-driven split would put each station near 0% or near 100%',
              loc='left', fontweight='bold', fontsize=10)
axb.set_xlim(0, max(60, b.B_pct.max() * 1.25))
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'k2_station_share.png'), dpi=160)
plt.close(fig)

print(f'\nWrote figures and tables to {OUT}')
