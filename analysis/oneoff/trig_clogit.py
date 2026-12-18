"""Conditional logit (strata = event + its same-hour same-month referents): is sunshine/warming still linked to heard su
once wind and rain (detection noise) are in the model?"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src/subtype"); import heard_triggers as H
from statsmodels.discrete.conditional_models import ConditionalLogit
W = H.hourly(); G = H.groups(); X = ["gust24", "rain24", "sw24", "dT24", "t_anom", "soilm", "snotel_depth"]
pos = pd.Series(np.arange(len(W)), W.index); A = W[X].to_numpy(); idx = W.index
for k in ["heard", "heard_M05", "loud", "silent", "eq"]:
    ev = G[k]; rows = []
    for i, t in enumerate(ev.t.dt.floor("h")):
        if t not in pos.index: continue
        p0 = pos[t]; offs = np.arange(-31, 32); offs = offs[np.abs(offs) > 2]
        c = p0 + offs * 24; c = c[(c >= 0) & (c < len(idx))]; c = c[[(idx[j].year, idx[j].month) == (t.year, t.month) for j in c]]
        for j, y in [(p0, 1)] + [(j, 0) for j in c]: rows.append((i, y, *A[j]))
    D = pd.DataFrame(rows, columns=["g", "y"] + X).dropna()
    Z = (D[X] - D[X].mean()) / D[X].std()
    for spec in (["sw24", "dT24", "t_anom"], ["gust24", "rain24", "sw24", "dT24", "t_anom"], X):
        r = ConditionalLogit(D.y, Z[spec], groups=D.g).fit(disp=0)
        print(k, "|", " ".join(f"{v} {np.exp(r.params[v]):.2f}[{np.exp(r.conf_int().loc[v,0]):.2f}-{np.exp(r.conf_int().loc[v,1]):.2f}]" for v in spec))
    print(flush=True)
