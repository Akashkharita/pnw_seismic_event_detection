import numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")].reset_index(drop=True)
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
exp = P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy()
v1 = np.sort(pd.to_datetime(pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start"]).rounded_start, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
F = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["t_catalog", "t_onset"])
v2 = np.sort(pd.to_datetime(F.t_catalog, utc=True).astype("int64").to_numpy() / 1e9 - 25)
def any_in(tc, e, lo, hi): return np.searchsorted(tc, e + hi, side="right") > np.searchsorted(tc, e + lo)
def est(tc, sel, lo, hi):
    e = exp[sel]; obs = any_in(tc, e, lo, hi).mean()
    ch = np.mean([any_in(tc, e + s, lo, hi).mean() for s in (-3600, -1800, 1800, 3600)])
    return obs, ch, (obs - ch) / (1 - ch)
sets = [("eq 0-20", (P.etype == "eq") & (P.dist <= 20)), ("eq 20-75", (P.etype == "eq") & P.dist.between(20, 75)),
        ("px 20-100", P.etype == "px"), ("su 0-20", (P.etype == "su") & (P.dist <= 20)),
        ("su 0-20 2021-25", (P.etype == "su") & (P.dist <= 20) & (P.t0 >= "2021-01-01"))]
for lab, sel in sets:
    s = sel.to_numpy()
    a = est(v1, s, -65, -15); b = est(v1, s, -110, 0); c = est(v2, s, -8, 12)
    print(f"{lab:17s} n {s.sum():5d} | v1 [-65,-15] obs {a[0]:.2f} ch {a[1]:.2f} -> {a[2]:.2f} | v1 [-110,0] {b[0]:.2f} ch {b[1]:.2f} -> {b[2]:.2f} | v2 [-8,12] obs {c[0]:.2f} ch {c[1]:.2f} -> {c[2]:.2f}")
