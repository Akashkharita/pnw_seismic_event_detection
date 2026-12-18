import numpy as np, pandas as pd
exec(open("loc_data.py").read().split("# refs")[0].replace("B.to_parquet", "#").replace("print(", "(lambda *a, **k: None)("))
R = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_true_loc_evids.csv")
P = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_pnsn.csv").drop_duplicates("evid"); P = P[("uw" + P.evid.astype(str)).isin(R.evid)].copy()
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601"); exp = P.t0.astype("int64").to_numpy() / 1e9
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start", "event_id"])
m["ts"] = pd.to_datetime(m.rounded_start, utc=True, format="ISO8601").astype("int64") / 1e9; m = m.sort_values("ts")
tc = m.ts.to_numpy(); ids = m.event_id.str[2:].astype(int).to_numpy()
rng = np.random.default_rng(1)
for lo, hi in [(-70, -20), (-60, -40)]:
    i0, i1 = np.searchsorted(tc, exp + lo), np.searchsorted(tc, exp + hi, side="right"); v = np.full(len(exp), -1)
    for k in np.nonzero(i1 > i0)[0]: v[k] = ids[i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] + 45 - exp[k])))]
    X = P.assign(v1=v).merge(B, left_on="v1", right_on="id")
    X["ee"] = km(X.lat, X.lon, X.elat, X.elon); X["ea"] = km(X.lat, X.lon, X.alat, X.alon)
    a = X[X.has == 1]
    d = [np.median(a.ea.values[b]) - np.median(a.ee.values[b]) for b in (rng.integers(0, len(a), len(a)) for _ in range(2000))]
    print(f"[{lo},{hi}] env n {len(X)} med {X.ee.median():.2f} | both n {len(a)} env {a.ee.median():.2f} amp {a.ea.median():.2f} diff 90% [{np.percentile(d,5):.1f}, {np.percentile(d,95):.1f}] env closer {(a.ee < a.ea).mean():.2f}")
