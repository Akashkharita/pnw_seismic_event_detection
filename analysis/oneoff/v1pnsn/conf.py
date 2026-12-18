import json, numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")].reset_index(drop=True)
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
exp = P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy()
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start", "most_common_class"])
m["t"] = pd.to_datetime(m.rounded_start, utc=True, format="ISO8601").astype("int64") / 1e9
m = m.sort_values("t"); tc = m.t.to_numpy(); lab = m.most_common_class.to_numpy()
LO, HI, CEN = -110, 0, -45
def labels(e):
    i0, i1 = np.searchsorted(tc, e + LO), np.searchsorted(tc, e + HI, side="right")
    out = np.full(len(e), None, object)
    for k in np.nonzero(i1 > i0)[0]:
        j = i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - (e[k] + CEN)))); out[k] = lab[j]
    return out
SH = (-3600, -1800, 1800, 3600)
res = {}
sets = [("eq", "0-20 km", (P.etype == "eq") & (P.dist <= 20)), ("eq", "20-75 km", (P.etype == "eq") & P.dist.between(20, 75)),
        ("px", "20-100 km", P.etype == "px"), ("su", "0-20 km", (P.etype == "su") & (P.dist <= 20))]
for cls, band, sel in sets:
    e = exp[sel.to_numpy()]; o = labels(e); cs = [labels(e + s) for s in SH]
    obs = np.mean(o != None); ch = np.mean([np.mean(c != None) for c in cs]); found = (obs - ch) / (1 - ch)
    cnt = {k: (o == k).sum() - np.mean([(c == k).sum() for c in cs]) for k in ["su", "eq", "px"]}
    tot = sum(max(v, 0) for v in cnt.values())
    share = {k: round(max(v, 0) / tot, 3) for k, v in cnt.items()}
    res[f"{cls} {band}"] = dict(cls=cls, band=band, n=int(sel.sum()), found=round(found, 3), chance=round(ch, 3), labelled=share)
    print(cls, band, res[f"{cls} {band}"])
# PNSN px clocks: real blasts
px = P[P.etype == "px"].copy(); lt = px.t0.dt.tz_convert("America/Los_Angeles")
res["pnsn_px_clock"] = dict(n=len(px), day=round(lt.dt.hour.between(8, 17).mean(), 3), weekday=round((lt.dt.dayofweek < 5).mean(), 3))
print("PNSN px", res["pnsn_px_clock"])
# PNSN su counts per year (<=20 km) for the 'how many more' line
su = P[(P.etype == "su") & (P.dist <= 20)]
res["pnsn_su_n"] = int(len(su)); res["pnsn_eq_n_0_20"] = int(((P.etype == "eq") & (P.dist <= 20)).sum())
json.dump(res, open("v1_pnsn.json", "w"), indent=1)
