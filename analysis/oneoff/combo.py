import pandas as pd, numpy as np
E = pd.read_parquet('/data/wsd01/ak287/trends/sizes.parquet')
A = pd.read_parquet('/data/wsd01/ak287/trends/amps.parquet'); A['station'] = A.station.astype(str)
SITE = {"UW.RCS": "RCS", "UW.RER": "RER", "UW.FMW": "FMW", "UW.LO2": "LON", "UW.LON": "LON"}
a = A[A.station.isin(SITE) & (A.snr_db >= 6)].assign(site=lambda x: x.station.map(SITE))
nsite = a.groupby('id').site.nunique()
E['n_old'] = E.id.map(nsite).fillna(0)
d = pd.read_csv('data/trends/station_days.csv', parse_dates=['day']); d['site'] = (d.net + '.' + d.sta).map(SITE)
full = d[d.usable & d.site.notna()].groupby('day').site.nunique(); full = set(full[full == 4].index)
E['day'] = pd.to_datetime(E.day); E['full'] = E.day.isin(full); E['year'] = E.day.dt.year
fd = pd.Series(sorted(full)); fdy = fd.groupby(fd.dt.year).size()
p = pd.read_csv('/data/wsd01/ak287/validate/matches_pnsn.csv', low_memory=False); p = p[(p.etype == 'eq') & (p.dist <= 20)]
p['t'] = pd.to_datetime(p.t, utc=True, format='ISO8601').dt.tz_localize(None); p['day'] = p.t.dt.normalize(); p['year'] = p.t.dt.year
pf = p[p.day.isin(full)]
out = {}
for cut in [-6.85, -6.6, -6.35]:
    for c in ['su', 'eq']:
        x = E[(E.label == c) & (E.S >= cut) & (E.n_old >= 2) & E.full]
        out[f'{c} S>={cut} old>=2 /day'] = (x.groupby('year').size() / fdy).round(2)
M = lambda s: round(4.13 + 0.5 * s, 2)
out['PNSN eq M>=1 /day (full days)'] = (pf[pf.mag >= 1].groupby('year').size() / fdy).round(3)
out['PNSN eq M>=0.5 /day'] = (pf[pf.mag >= 0.5].groupby('year').size() / fdy).round(3)
out['full days'] = fdy
print(pd.DataFrame(out).T.to_string())
print('cuts as M:', [M(c) for c in [-6.85, -6.6, -6.35]])
# seasonal for su combo
x = E[(E.label == 'su') & (E.S >= -6.6) & (E.n_old >= 2) & E.full]
fdm = fd.groupby(fd.dt.month).size(); print('su S>=-6.6 old>=2 by month /day', (x.groupby(x.day.dt.month).size() / fdm).round(1).tolist())
# matched PNSN eq: fraction of PNSN M>=1 found as catalog events with old>=2 by year (completeness check)
m = pd.read_csv('/data/wsd01/ak287/validate/matches_pnsn.csv', low_memory=False); m = m[(m.etype == 'eq') & (m.dist <= 20) & (m.mag >= 1)]
m['year'] = pd.to_datetime(m.t, utc=True, format='ISO8601').dt.year; m['n_old'] = m.cat_id.map(nsite).fillna(0)
print('PNSN M>=1 within 20 km seen by >=2 old sites:', m.groupby('year').apply(lambda g: round((g.n_old >= 2).mean(), 2)).tolist())
print('--- label-independent: all classes (su+eq+px+noise+far_eq) with old>=2 on full days, per day')
L = pd.read_pickle('/data/wsd01/ak287/final/labels.pkl')[['id', 'label', 'far_quake']]
EE = E.drop(columns='label').merge(L, on='id')
for cut in [-6.85, -6.6, -6.35, -6.0]:
    x = EE[(EE.S >= cut) & (EE.n_old >= 2) & EE.full]
    tot = (x.groupby('year').size() / fdy).round(2); sh = x.groupby('year').label.value_counts(normalize=True).unstack().round(2)
    print(f'S>={cut} (M {M(cut)}) all/day', tot.tolist()); print('   share su', sh.su.tolist()); print('   share eq', sh.eq.tolist())
