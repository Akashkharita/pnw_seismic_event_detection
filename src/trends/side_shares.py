"""Side pattern without the number-of-days effect: each side's share of located su per year (slide ch12 4_sides).
  ~/miniconda3/envs/surface/bin/python src/trends/side_shares.py   ->  data/trends/side_shares.json
"""
# Each side's share of the located su per year, 15-year change from a binomial fit (cancels number of days, overall level).
# Same events, same days (all six CORE stations up); two location sets: 2010 stations ("changing") and the six CORE ("core").
import os, sys, json
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/trends")
import loc_stability as LS, fixed_loc as FL
from sectors import sector
from su_subsets import cleaned
U = LS.usable(); S, D, _ = cleaned()
core = U[sorted(LS.CORE)].all(axis=1)
Dc = D[D.d.map(core).fillna(False)]
yrs = sorted(Dc.year.unique())
out = {}
for tag, f in (("changing", os.path.join(FL.OUT, "all.csv")), ("core", os.path.join(LS.OUT, "all.csv"))):
    Sc = S[S.d.isin(set(Dc.d))].merge(pd.read_csv(f, usecols=["id", "lat", "lon"]), on="id", how="left")
    Sc["side"], _ = sector(Sc.lat, Sc.lon); Sc = Sc[Sc.side.notna()]
    na = Sc.groupby("year").size().reindex(yrs).fillna(0).values
    out[tag] = {"n_located": int(na.sum())}
    for k in LS.SIDES:
        n = Sc[Sc.side == k].groupby("year").size().reindex(yrs).fillna(0).values
        def fit(i):
            X = sm.add_constant((np.asarray(yrs)[i] - 2017.5) / 15)
            return sm.GLM(np.c_[n[i], na[i] - n[i]], X, family=sm.families.Binomial()).fit().params[1]
        b = fit(np.arange(len(yrs))); rng = np.random.default_rng(0)
        bs = [fit(i) for i in (rng.choice(len(yrs), len(yrs)) for _ in range(2000)) if len(set(i)) > 2]
        p0 = n.sum() / na.sum()
        sr = lambda v: round(float(np.exp(v) / (1 - p0 + p0 * np.exp(v))), 2)   # odds ratio -> share ratio at the mean share
        o = out[tag][k] = dict(f=dict(f=sr(b), lo=sr(np.percentile(bs, 5)), hi=sr(np.percentile(bs, 95))), share=round(float(p0), 3),
                               share_y={int(y): round(float(a / t), 3) for y, a, t in zip(yrs, n, na) if t})
        print(f"{tag:8s} {k:7s} share {p0:.3f}  15-yr x{o['f']['f']} [{o['f']['lo']}-{o['f']['hi']}]{' *' if o['f']['hi'] < 1 or o['f']['lo'] > 1 else ''}")
json.dump(out, open(os.path.join(LS.TR, "side_shares.json"), "w"), indent=1)
