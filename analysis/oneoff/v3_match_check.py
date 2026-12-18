import pandas as pd, numpy as np
L = pd.read_csv("/data/wsd01/ak287/relabel_v3/labels.csv")
T = pd.read_csv("/data/wsd01/ak287/catalog_v3/events_tiers.csv", usecols=["event_id","onset","tier","year","core8_healthy"])
E = T.merge(L[["event_id","label"]], on="event_id").sort_values("onset")
F = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id","t_onset","label"])
F["v2on"] = pd.to_datetime(F.t_onset).astype("int64")/1e9; F = F.sort_values("v2on")
m = pd.merge_asof(E, F[["v2on","label"]].rename(columns={"label":"v2"}), left_on="onset", right_on="v2on", direction="nearest", tolerance=90)
d = (m.v2on - m.onset).dropna(); print("v2 onset - v3 onset, s: pct", np.percentile(d,[5,25,50,75,95]).round(1))
for tol in [20,40,60]:
    k = (m.v2on - m.onset).between(-tol+10, tol+10)   # centre on the +10 s offset if any
    print(tol, "matched frac", k.mean().round(3), m[k].groupby("tier").size().div(m.groupby("tier").size()).round(3).to_dict())
k = (m.v2on - m.onset).abs() <= 60; mm = m[k]
for t in ["A","B","C"]:
    x = mm[mm.tier==t]; print(f"tier {t} agree {(x.label==x.v2).mean():.3f} n={len(x)}")
A = E[(E.tier=="A") & (E.year==2025)]
print(pd.crosstab(pd.to_datetime(A.onset, unit="s").dt.month, A.label).to_string())
