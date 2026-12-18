import pandas as pd, numpy as np
c = pd.read_parquet('/data/wsd01/ak287/final/catalog.parquet', columns=['id','t_onset','label','n_sta','top_station_d_summit_km'])
a = pd.read_parquet('/data/wsd01/ak287/trends/amps.parquet', columns=['id','snr_db'])
s3 = a.groupby('id').snr_db.apply(lambda v: np.median(np.sort(v.values)[-3:]))
c['snr3'] = c.id.map(s3)
c = c.sort_values('t_onset').reset_index(drop=True)
t = c.t_onset.values.astype('datetime64[s]').astype(np.int64); snr = c.snr3.fillna(0).values
print(c.label.value_counts()); print('snr3 su quantiles', c[c.label=='su'].snr3.quantile([.1,.25,.5,.75,.9]).round(1).tolist())
for pre, post in [(60,300),(120,600)]:
    lo = np.searchsorted(t, t - pre); hi = np.searchsorted(t, t + post, side='right')
    # louder neighbour (>= own snr - 6 dB) anywhere in the window
    iso = np.ones(len(c), bool)
    for i in np.where((c.label=='su').values & (snr>=18))[0]:
        j = np.r_[lo[i]:i, i+1:hi[i]]
        if len(j) and (snr[j] >= snr[i]-6).any(): iso[i] = False
    m = (c.label=='su') & (snr>=18)
    print(pre, post, 'su snr>=18:', m.sum(), 'isolated:', (m & iso).sum(), f'{(m&iso).sum()/m.sum():.2f}')
    print(c[m & iso].t_onset.dt.year.value_counts().sort_index().tolist())
    print('month share iso vs all', (c[m&iso].t_onset.dt.month.value_counts(normalize=True).sort_index().round(3).values - c[m].t_onset.dt.month.value_counts(normalize=True).sort_index().round(3).values).round(3))
