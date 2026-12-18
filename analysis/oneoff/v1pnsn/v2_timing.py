import json, numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv"); P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")]
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
F = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["t_onset", "t_catalog"])
v1 = np.sort(pd.to_datetime(pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start"]).rounded_start, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
T = {"v1": v1, "v2_onset": np.sort(pd.to_datetime(F.t_onset, utc=True).astype("int64").to_numpy() / 1e9), "v2_catalog": np.sort(pd.to_datetime(F.t_catalog, utc=True).astype("int64").to_numpy() / 1e9)}
out = {}
for key, sel in [("eq_near", (P.etype == "eq") & (P.dist <= 20)), ("su", (P.etype == "su") & (P.dist <= 20))]:
    e = (P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy())[sel.to_numpy()]
    for name, tc in T.items():
        i0, i1 = np.searchsorted(tc, e - 300), np.searchsorted(tc, e + 300)
        d = np.concatenate([tc[i0[k]:i1[k]] - e[k] for k in range(len(e))])
        h, b = np.histogram(d, bins=np.arange(-300, 301, 5)); v = h / len(e); c = b[:-1] + 2.5; bg = v[np.abs(c) >= 200].mean(); ex = v - bg
        m = (c >= -150) & (c <= 150); pk = c[m][np.argmax(ex[m])]
        print(key, name, "n", len(e), "peak at", pk, "excess within ±15 s of peak", round(ex[(c >= pk - 15) & (c <= pk + 15)].sum(), 3))
        out[f"{key}_{name}"] = dict(c=c.tolist(), ex=ex.tolist(), n=int(len(e)))
json.dump(out, open("v2_timing.json", "w"))
