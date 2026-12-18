"""px vs su among near-summit (<=5 km) matched events: n_sta, SNR, pre-event noise."""
import os, sys
import numpy as np, pandas as pd
from multiprocessing import Pool

S = os.path.dirname(os.path.abspath(__file__)) + '/'
ROOT = '/home/ak287/pnw_seismic_event_detection/'

# --- events: old located matched to v2 (J>=0.6), near summit
o = pd.read_pickle(S + 'match2.pkl'); J = np.load(S + 'J.npy'); I = np.load(S + 'I.npy')
v = pd.read_csv(ROOT + 'data/catalog_v2/events.csv', usecols=['event_id', 't', 'label', 'n_sta'])
v['ts'] = pd.to_datetime(v.t, utc=True, format='mixed'); v = v.sort_values('ts').reset_index(drop=True)
ok = J >= 0.6
o = o[ok].copy()
o['vid'] = v.event_id.values[I[ok]]; o['v2'] = v.label.values[I[ok]]; o['n_sta'] = v.n_sta.values[I[ok]]
o['vt'] = v.ts.values[I[ok]]
o = o[o.dist_from_summit_km <= 5].drop_duplicates('vid')
print('events', len(o))

# --- members of those events
m = pd.read_csv(ROOT + 'data/catalog_v2/members.csv.gz')
m = m[m.event_id.isin(set(o.vid))].copy()
print('members', len(m))

# --- pre-event noise per member from envelopes: mean lms over [ts-200, ts-20]
m['day'] = pd.to_datetime(m.ts - 20, unit='s', utc=True).dt.strftime('%Y%m%d')

def noise_for(args):
    key, rows = args
    sta, day = key
    f = f"{ROOT}data/envelopes/{day[:4]}/{sta}_{day}.npz"
    out = np.full(len(rows), np.nan)
    if not os.path.exists(f):
        return rows.index.values, out
    z = np.load(f); e0 = float(z['e0']); lms = z['lms'].astype(np.float64)
    for k, ts in enumerate(rows.ts.values):
        a, b = int(ts - 200 - e0), int(ts - 20 - e0)
        if a < 0 or b > len(lms):
            continue
        seg = lms[a:b]; seg = seg[np.isfinite(seg)]
        if len(seg) > 60:
            out[k] = np.median(seg)
    return rows.index.values, out

groups = [(k, g[['ts']]) for k, g in m.groupby(['sta', 'day'])]
with Pool(40) as p:
    res = p.map(noise_for, groups, chunksize=50)
m['noise'] = np.nan
for idx, val in res:
    m.loc[idx, 'noise'] = val
print('noise coverage', m.noise.notna().mean().round(3))

m['lsnr'] = np.log10(m.snr.clip(lower=1e-3))
f = m.groupby('event_id').agg(snr_med=('lsnr', 'median'), snr_max=('lsnr', 'max'),
                              noise_med=('noise', 'median'))
o = o.merge(f, left_on='vid', right_index=True)
o['month'] = pd.to_datetime(o.vt, utc=True).dt.month
o['year'] = pd.to_datetime(o.vt, utc=True).dt.year
o.to_pickle(S + 'reg_table.pkl')

# --- regressions
import statsmodels.formula.api as smf
d = o.dropna(subset=['snr_med', 'noise_med']).copy()
d['log_nsta'] = np.log(d.n_sta)
for c in ['log_nsta', 'snr_med', 'snr_max', 'noise_med']:
    d[c + '_z'] = (d[c] - d[c].mean()) / d[c].std()
print('\ncorrelations:\n', d[['log_nsta', 'snr_med', 'snr_max', 'noise_med']].corr().round(2))

for lab in ['v2', 'final_class']:
    dd = d[d[lab].isin(['px', 'su'])].copy(); dd['y'] = (dd[lab] == 'px').astype(int)
    print(f'\n===== label={lab}  n={len(dd)}  px rate={dd.y.mean():.3f}')
    for form in ['y ~ log_nsta_z + snr_med_z + noise_med_z',
                 'y ~ log_nsta_z + snr_med_z + noise_med_z + C(month) + C(year)']:
        r = smf.logit(form, dd).fit(disp=0)
        tab = pd.DataFrame({'OR_per_SD': np.exp(r.params), 'lo': np.exp(r.conf_int()[0]),
                            'hi': np.exp(r.conf_int()[1]), 'p': r.pvalues})
        print('\n', form, f' pseudoR2={r.prsquared:.3f}')
        print(tab.loc[[i for i in tab.index if not i.startswith('C(')]].round(3).to_string())
