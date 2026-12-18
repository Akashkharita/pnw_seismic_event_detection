import numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")].reset_index(drop=True)
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["event_id", "rounded_start", "most_common_class", "num_stations"])
m["t"] = pd.to_datetime(m.rounded_start, utc=True, format="ISO8601"); m = m.sort_values("t").reset_index(drop=True)
tc = m.t.astype("int64").to_numpy() / 1e9
exp = P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy()
def match(lo, hi, centre):
    i0, i1 = np.searchsorted(tc, exp + lo), np.searchsorted(tc, exp + hi, side="right")
    best = np.full(len(P), -1)
    for k in range(len(P)):
        if i1[k] > i0[k]: best[k] = i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - (exp[k] + centre))))
    lab = np.where(best >= 0, m.most_common_class.to_numpy()[np.maximum(best, 0)], None)
    return best, lab
W = (-65, -15, -45)
best, lab = match(*W)
ctrl = [match(-150, -100, -125), match(100, 150, 125)]
P["v1_label"] = lab; P["v1_id"] = np.where(best >= 0, m.event_id.to_numpy()[np.maximum(best, 0)], None)
for j, (b, l) in enumerate(ctrl): P[f"c{j}"] = l
P["band"] = pd.cut(P.dist, [-1, 10, 20, 40, 75, 100], labels=["0-10", "10-20", "20-40", "40-75", "75-100"])
rows = []
for (c, band), g in P.groupby(["etype", "band"], observed=True):
    obs = g.v1_label.notna().mean(); bg = np.mean([g.c0.notna().mean(), g.c1.notna().mean()])
    true = (obs - bg) / (1 - bg)
    r = dict(cls=c, band=band, n=len(g), matched=round(obs, 3), chance=round(bg, 3), found=round(true, 3))
    for k in ["eq", "px", "su"]:
        o = (g.v1_label == k).sum(); cb = np.mean([(g.c0 == k).sum(), (g.c1 == k).sum()])
        r[f"as_{k}"] = o - cb
    s = sum(r[f"as_{k}"] for k in ["eq", "px", "su"])
    for k in ["eq", "px", "su"]: r[f"as_{k}"] = round(r[f"as_{k}"] / s, 3) if s > 0 else np.nan
    rows.append(r)
T = pd.DataFrame(rows); print(T.to_string())
print()
for c, g in P.groupby("etype"):
    obs = g.v1_label.notna().mean(); bg = np.mean([g.c0.notna().mean(), g.c1.notna().mean()])
    o = {k: (g.v1_label == k).sum() - np.mean([(g.c0 == k).sum(), (g.c1 == k).sum()]) for k in ["eq", "px", "su"]}; s = sum(o.values())
    print(c, len(g), "found", round((obs - bg) / (1 - bg), 3), "chance", round(bg, 3), {k: round(v / s, 3) for k, v in o.items()})
P.to_csv("pnsn_v1_matches.csv", index=False)
