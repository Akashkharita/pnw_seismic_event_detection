# Export the onset-position shift test (src/review/shift_test/) and the training-window facts behind it
# for stage 10 of the labelling dashboard -> data/label_rules/shift_test.json
import json, os
import numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
z = np.load(os.path.join(ROOT, 'src/review/shift_test/shift_probs.npz'), allow_pickle=True)
P, off, cls = z['P'], z['offsets'], z['cls']
NAMES = ['eq', 'px', 'no', 'su']
BINS = [(100, 80), (79, 60), (59, 41), (40, 5), (4, 0), (-1, -20), (-21, -40), (-41, -60)]

out = dict(offsets=off.tolist(), curves={}, bins=[list(b) for b in BINS], table={}, n={})
for k in ['px', 'eq', 'su']:
    Pk = P[cls == k]
    out['n'][k] = int(len(Pk))
    out['curves'][k] = {n: np.round(np.nanmean(Pk[:, :, j], 0), 3).tolist() for j, n in enumerate(NAMES)}
    rows = []
    for a, b in BINS:
        p = Pk[:, (off <= a) & (off >= b)].reshape(-1, 4)
        p = p[~np.isnan(p).any(1)]
        am = p.argmax(1)
        rows.append({n: round(float((am == j).mean()), 3) for j, n in enumerate(NAMES)})
    out['table'][k] = rows

# training-window facts (PNWML metadata used by the QuakeXNet training notebook)
meta = '/data/whd02/niyiyu_data/PNWML/'
c = pd.read_csv(meta + 'comcat/metadata.csv', low_memory=False)
e = pd.read_csv(meta + 'exotic/metadata.csv', low_memory=False)
px = c[c.source_type == 'explosion']; su = e[e.source_type == 'surface event']
pxp = px.trace_P_arrival_sample / px.trace_sampling_rate_hz
sup = su.trace_P_arrival_sample / su.trace_sampling_rate_hz
out['training'] = dict(window_s=100, onset_lo=5, onset_hi=40,
                       px_traces=int(len(px)), px_p_q05=round(float(pxp.quantile(.05)), 1), px_p_q95=round(float(pxp.quantile(.95)), 1),
                       su_traces=int(len(su)))
out['built'] = pd.Timestamp.now(tz='UTC').strftime('%Y-%m-%d')
json.dump(out, open(os.path.join(ROOT, 'data/label_rules/shift_test.json'), 'w'), separators=(',', ':'))
print(out['training'], out['n'])
