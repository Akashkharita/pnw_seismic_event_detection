import numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")].reset_index(drop=True)
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
exp = P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy()
v1 = np.sort(pd.to_datetime(pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start"]).rounded_start, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
F = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["t_onset"])
v2 = np.sort(pd.to_datetime(F.t_onset, utc=True).astype("int64").to_numpy() / 1e9)
B = np.arange(-400, 401, 10); c = B[:-1] + 5
def found(tc, sel):
    e = exp[sel]; H = np.zeros(len(B) - 1)
    i0, i1 = np.searchsorted(tc, e - 400), np.searchsorted(tc, e + 400)
    for k in range(len(e)): H += np.histogram(tc[i0[k]:i1[k]] - e[k], bins=B)[0]
    H /= sel.sum(); bg = H[np.abs(c) >= 250].mean(); ex = H - bg
    return ex[(c >= -150) & (c <= 0)].sum(), ex[(c >= -150) & (c <= 50)].sum()
for lab, sel in [("eq 0-20", (P.etype == "eq") & (P.dist <= 20)), ("eq 20-75", (P.etype == "eq") & P.dist.between(20, 75)),
                 ("px 20-100", P.etype == "px"), ("su 0-20", (P.etype == "su") & (P.dist <= 20)),
                 ("su 0-20, 2021-25", (P.etype == "su") & (P.dist <= 20) & (P.t0 >= "2021-01-01"))]:
    s = sel.to_numpy()
    print(f"{lab:18s} n {s.sum():5d}  v1 found {found(v1, s)[0]:.2f}/{found(v1, s)[1]:.2f}   v2 found {found(v2, s)[0]:.2f}/{found(v2, s)[1]:.2f}")
