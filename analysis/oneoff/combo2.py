import pandas as pd, numpy as np
E = pd.read_parquet('/data/wsd01/ak287/trends/sizes.parquet').drop(columns='label')
L = pd.read_pickle('/data/wsd01/ak287/final/labels.pkl')[['id', 'label']]
E = E.merge(L, on='id')
SITE = {"UW.RCS": "RCS", "UW.RER": "RER", "UW.FMW": "FMW", "UW.LO2": "LON", "UW.LON": "LON"}
st = pd.read_csv('data/catalog_v2/events.csv', usecols=['event_id', 'stations']); st['id'] = 'v2_' + st.event_id.astype(str)
st['n_old'] = st.stations.fillna('').map(lambda s: len({SITE[x] for x in s.split(',') if x in SITE}))
E = E.merge(st[['id', 'n_old']], on='id')
d = pd.read_csv('data/trends/station_days.csv', parse_dates=['day']); d['site'] = (d.net + '.' + d.sta).map(SITE)
full = d[d.usable & d.site.notna()].groupby('day').site.nunique(); full = set(full[full == 4].index)
E['day'] = pd.to_datetime(E.day); E['full'] = E.day.isin(full); E['year'] = E.day.dt.year
fd = pd.Series(sorted(full)); fdy = fd.groupby(fd.dt.year).size(); fdm = fd.groupby(fd.dt.month).size()
M = lambda s: round(4.13 + 0.5 * s, 2)
for k in [3, 4]:
    print(f'=== detected by >= {k} of the 4 old sites (catalog detection list), full days, per day')
    for cut in [-99, -6.85, -6.6, -6.35]:
        x = E[(E.S >= cut) & (E.n_old >= k) & E.full]
        r = {c: (x[x.label == c].groupby('year').size() / fdy).round(2) for c in ['su', 'eq']}
        print(f'S>={cut} (M {M(cut)}): all', (x.groupby('year').size() / fdy).round(1).tolist())
        print('     su', r['su'].tolist()); print('     eq', r['eq'].tolist())
    x = E[(E.S >= -6.6) & (E.n_old >= k) & E.full & (E.label == 'su')]
    print('  su S>=-6.6 by month/day', (x.groupby(x.day.dt.month).size() / fdm).round(2).tolist())
m = pd.read_csv('/data/wsd01/ak287/validate/matches_pnsn.csv', low_memory=False); m = m[(m.etype == 'eq') & (m.dist <= 20) & (m.mag >= 1)]
m['year'] = pd.to_datetime(m.t, utc=True, format='ISO8601').dt.year; m['n_old'] = m.cat_id.map(st.set_index('id').n_old).fillna(0)
m['day'] = pd.to_datetime(m.t, utc=True, format='ISO8601').dt.tz_localize(None).dt.normalize(); m = m[m.day.isin(full)]
print('PNSN M>=1 within 20 km (full days): n', m.groupby('year').size().tolist())
print('  share caught by >=3 old sites', m.groupby('year').apply(lambda g: round((g.n_old >= 3).mean(), 2)).tolist())
print('  per day, PNSN', (m.groupby('year').size() / fdy).round(3).tolist())
x = E[(E.n_old >= 3) & (E.label == 'su')]
dd = x.groupby('day').size()
print('heat dome, su seen by >=3 old sites per day (all sizes):', dd['2021-06-22':'2021-07-04'].to_dict().values(), 'June 2021 median', dd['2021-06'].median())
xs = x[x.S >= -6.85]; ds = xs.groupby('day').size()
print('  S>=-6.85:', list(ds.reindex(pd.date_range('2021-06-22', '2021-07-04'), fill_value=0).values), 'June median', ds.reindex(pd.date_range('2021-06-01', '2021-06-30'), fill_value=0).median())
x2 = E[(E.n_old >= 3) & (E.label == 'eq') & (E.S >= -6.6)]; d2 = x2.groupby(x2.day.dt.to_period('M')).size()
print('eq S>=-6.6 >=3 old, 2025 by month:', d2['2025-01':'2025-12'].to_dict())
