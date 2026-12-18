import json, numpy as np, pandas as pd
src = open('data/label_rules/phase2_assoc_blind.py').read()
exec(src[:src.index("def assoc(")])
print("events", len(ev), "classes", pd.Series(y).value_counts().to_dict())
rows = []
for e, d, yy in zip(ev, D, y):
    if not len(d): continue
    tt = 0.0 if yy == 'su' else 0.0
    rel = d[(d.tp >= -30) & (d.tp <= 150)]
    if rel.sta.nunique() < 3: continue
    first = rel.sort_values('ts').drop_duplicates('sta')               # each station's earliest-starting detection
    medp = rel.tp.median()
    near = rel.assign(dd=(rel.tp - rel.tp.median()).abs()).sort_values('dd').drop_duplicates('sta')
    rows.append(dict(cls=yy, n=rel.sta.nunique(), ts_iqr=np.subtract(*np.percentile(first.ts, [75, 25])), tp_iqr=np.subtract(*np.percentile(near.tp, [75, 25])),
                     first_px=(first.cls == 'px').mean(), first_su=(first.cls == 'su').mean(), first_eq=(first.cls == 'eq').mean(),
                     near_px=(near.cls == 'px').mean(), near_su=(near.cls == 'su').mean(), near_eq=(near.cls == 'eq').mean(),
                     multi=(rel.groupby('sta').size() > 1).mean()))
R = pd.DataFrame(rows); print(len(R))
print(R.groupby('cls')[['ts_iqr', 'tp_iqr']].median().round(1))
print(R.groupby('cls')[['first_px', 'first_su', 'first_eq', 'near_px', 'near_su', 'near_eq', 'multi']].mean().round(3))
R.to_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/start_peak_stats.csv", index=False)
