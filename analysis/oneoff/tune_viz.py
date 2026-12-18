import json, numpy as np, pandas as pd
D = pd.read_csv("data/locate/enveloc_tune_errors.csv")
SLAT, SLON = 46.8529, -121.7604
km = lambda a, b, c, d: np.hypot((a - c) * 110.57, (b - d) * 111.32 * np.cos(np.radians((a + c) / 2)))
T = D.drop_duplicates("id")[["id", "set", "tlat", "tlon", "day", "year"]].copy()
T["dsum"] = km(T.tlat, T.tlon, SLAT, SLON)
out = {}
for s in ("tune", "esec"):
    t = T[T.set == s]
    out[s + "_summit_med"] = round(t.dsum.median(), 2); out[s + "_n"] = len(t)
    out[s + "_hist"] = np.histogram(t.dsum.clip(upper=11.99), bins=np.arange(0, 12.5, 0.5))[0].tolist()
# held-out folds, same procedure and seed as enveloc_tune.report
tune = D[D.set == "tune"]; P = tune.pivot_table(index="id", columns="config", values="err")
day = tune.drop_duplicates("id").set_index("id").day.reindex(P.index); base = "prod_190"
def pick(ids):
    cov0 = P.loc[ids, base].notna().sum(); s = P.loc[ids].agg(["median", "count"]).T
    return s[s["count"] >= 0.9 * cov0]["median"].idxmin()
rng = np.random.default_rng(0); days = day.unique(); G = []
for k in range(50):
    half = set(rng.choice(days, len(days) // 2, replace=False))
    A = P.index[day.isin(half)]; B = P.index[~day.isin(half)]
    for tr, te in ((A, B), (B, A)):
        c = pick(tr); both = P.loc[te, list(dict.fromkeys([c, base]))].dropna()
        G.append(round(both[base].median() - both[c].median(), 3))
out["gains"] = G; out["gain_med"] = float(np.median(G)); out["gain_pos"] = float(np.mean(np.array(G) > 0))
# one factor table
cf = lambda c: (round(tune[tune.config == c].err.median(), 2), int(tune[tune.config == c].err.count()))
out["factors"] = {"speed": [[v] + list(cf(f"fine_{v}_flat_190")) for v in [1.0,1.5,2.0,2.5,3.0,3.5,4.0]],
   "terrain": [[n] + list(cf(c)) for n, c in (("flat", "fine_4.0_flat_190"), ("terrain (DEM)", "fine_4.0_topo_190"))],
   "grid": [[n] + list(cf(c)) for n, c in (("per-event 20×25", "evt_4.0_flat_190"), ("fine 0.4 km", "fine_4.0_flat_190"))],
   "window": [[n] + list(cf(f"fine_4.0_flat_{n}")) for n in (190, 100, 60)]}
out["prod"] = cf(base)
# summit guess and medians on events located by prod
for s in ("tune", "esec"):
    Q = D[D.set == s].pivot_table(index="id", columns="config", values="err")
    ids = Q[["prod_190", "fine_4.0_flat_190"]].dropna().index
    t = T.set_index("id").loc[ids]
    out[s + "_cmp"] = dict(n=len(ids), summit=round(t.dsum.median(), 2), prod=round(Q.loc[ids, "prod_190"].median(), 2), best=round(Q.loc[ids, "fine_4.0_flat_190"].median(), 2))
E = D[D.set == "esec"].pivot_table(index="id", columns="config", values="err")[["prod_190", "fine_4.0_flat_190"]].dropna()
E = E.join(T.set_index("id")[["dsum", "year"]])
out["esec_ev"] = [[i, int(r.year), round(r.prod_190, 2), round(r["fine_4.0_flat_190"], 2), round(r.dsum, 2)] for i, r in E.sort_values("prod_190").iterrows()]
# era
tt = tune[tune.config == base]
out["era"] = [[e, round(g.err.median(), 2), int(g.err.count())] for e, g in tt.groupby(np.where(tt.year <= 2017, "2010–17", "2018–25"))]
print(json.dumps(out))
