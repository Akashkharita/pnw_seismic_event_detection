import json, re, base64, numpy as np, pandas as pd
s = open("/home/ak287/pnw_seismic_event_detection/dashboard/rainier_atlas.html").read()
J = json.loads(re.search(r'id="d-json">(.*?)</script>', s, re.S).group(1))
raw = base64.b64decode(re.search(r'id="d-ev">(.*?)</script>', s, re.S).group(1).strip())
N = J["N"]; E = {}
for name, dt, off in J["layout"]:
    E[name] = np.frombuffer(raw, dtype=np.dtype(dt), count=N, offset=off)
SL, SO = J["geo"]["summit"]
B = pd.DataFrame(dict(id=E["id"], t=E["t"], c=E["c"], ns=E["ns"], has=E["has"], ans=E["ans"], gap=E["gap"], edge=E["edge"], r2=E["r2"] / 100,
                      elat=SL + E["elat"] / 1e4, elon=SO + E["elon"] / 1e4, alat=SL + E["alat"] / 1e4, alon=SO + E["alon"] / 1e4))
B.loc[B.has == 0, ["alat", "alon"]] = np.nan
km = lambda a1, o1, a2, o2: np.hypot((a2 - a1) * 111.19, (o2 - o1) * 111.19 * np.cos(np.radians(46.85)))
B["d_env"] = km(SL, SO, B.elat, B.elon); B["d_amp"] = km(SL, SO, B.alat, B.alon); B["sep"] = km(B.elat, B.elon, B.alat, B.alon)
B["good"] = (B.ans >= 5) & (B.gap <= 200) & (B.has == 1)
B.to_parquet("v1_blob.parquet")
su = B[B.c == 0]
print("blob N", N, "su", len(su), "px", (B.c == 1).sum())
print("AmpLoc has", B.has.mean().round(3), "ans>=5", ((B.ans >= 5) & (B.has == 1)).mean().round(3), "gap<=200", ((B.gap <= 200) & (B.has == 1)).mean().round(3), "good", B.good.mean().round(3), "edge", (B.edge == 1).mean().round(3))
print("ans dist:", B[B.has == 1].ans.clip(upper=10).value_counts(normalize=True).sort_index().round(3).to_dict())
print("edge among good", B[B.good].edge.mean().round(3))
# refs
R = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_true_loc_evids.csv")
P = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_pnsn.csv").drop_duplicates("evid"); P["evid_s"] = "uw" + P.evid.astype(str); P = P[P.evid_s.isin(R.evid)].copy()
print("refs", len(P), P.etype.value_counts().to_dict(), "dist med", P.dist.median())
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601"); P = P[P.t0 < "2026-01-01"]
exp = P.t0.astype("int64").to_numpy() / 1e9
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start", "event_id", "most_common_class"])
m["ts"] = pd.to_datetime(m.rounded_start, utc=True, format="ISO8601").astype("int64") / 1e9; m = m.sort_values("ts")
tc = m.ts.to_numpy(); ids = m.event_id.str[2:].astype(int).to_numpy()
def near(e, lo=-70, hi=-20, cen=-45):
    i0, i1 = np.searchsorted(tc, e + lo), np.searchsorted(tc, e + hi, side="right"); out = np.full(len(e), -1)
    for k in np.nonzero(i1 > i0)[0]: out[k] = ids[i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - (e[k] + cen))))]
    return out
P["v1"] = near(exp)
ch = np.mean([(near(exp + s_) >= 0).mean() for s_ in (-3600, -1800, 1800, 3600)])
print("ref matched", (P.v1 >= 0).mean().round(3), "chance", round(ch, 3))
X = P.merge(B, left_on="v1", right_on="id", how="inner")
X["err_env"] = km(X.lat, X.lon, X.elat, X.elon); X["err_amp"] = km(X.lat, X.lon, X.alat, X.alon)
X["d_ref"] = km(SL, SO, X.lat, X.lon)
print("refs with v1 ENVELOC", len(X), "with AmpLoc", X.has.sum(), "good", X.good.sum())
print("ENVELOC err med/p90", X.err_env.median(), X.err_env.quantile(.9))
a = X[X.has == 1]; print("same events: ENV", a.err_env.median(), "AMP", a.err_amp.median(), "AMP p90", a.err_amp.quantile(.9), "env closer", (a.err_env < a.err_amp).mean())
g = X[X.good]; print("good: ENV", g.err_env.median(), "AMP", g.err_amp.median(), len(g))
print("summit guess on same", X.d_ref.median())
X.to_csv("v1_ref_errors.csv", index=False)
