import numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")]
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["event_id", "rounded_start", "most_common_class", "num_stations"])
m["t"] = pd.to_datetime(m.rounded_start, utc=True, format="ISO8601"); m = m.sort_values("t").reset_index(drop=True)
tc = m.t.astype("int64").to_numpy() / 1e9
exp = P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy()
i = np.searchsorted(tc, exp)
dts = []
for k in range(len(exp)):
    cand = tc[max(0, i[k] - 20): i[k] + 20] - exp[k]
    cand = cand[np.abs(cand) <= 150]
    dts.extend(cand.tolist())
h, b = np.histogram(dts, bins=np.arange(-150, 151, 10))
for lo, n in zip(b[:-1], h): print(f"{lo:5d} {n:6d} " + "#" * int(60 * n / h.max()))
print(P.etype.value_counts())
