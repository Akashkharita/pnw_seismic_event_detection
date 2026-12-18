# Which "other" events rise before Rainier rock & ice failures: confident vs uncertain labels, eq vs noise
import sys, numpy as np, pandas as pd
sys.path.insert(0, "src/precursors")
from precursors import OUT, GAP, BG
C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["t_catalog", "label", "margin", "top_station_d_summit_km", "M"])
T = pd.read_csv(OUT + "/targets.csv"); T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601")
T = T[(T.t >= pd.Timestamp("2010-02-15", tz="UTC")) & T.lat.notna()].reset_index(drop=True)
t0s = T.t.astype("int64").to_numpy() / 1e9
iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])
ts = t0s[iso & T.kind.isin(["rock fall", "ice fall", "large su"]).to_numpy()]
C["tt"] = pd.to_datetime(C.t_catalog, utc=True).astype("int64") / 1e9
def r(tt, d):
    tt = np.sort(tt)
    n = sum(np.searchsorted(tt, t - GAP * 86400) - np.searchsorted(tt, t - d) for t in ts)
    e = sum((np.searchsorted(tt, t + BG[1] * 86400) - np.searchsorted(tt, t + BG[0] * 86400)) / (BG[1] - BG[0]) * d / 86400 for t in ts)
    return f"1 h x{n/e:.2f}" if d == 3600 else f"{d/3600:.0f} h x{n/e:.2f}"
for name, m in [("eq confident (margin>=0.5)", (C.label == "eq") & (C.margin >= 0.5)), ("eq uncertain", (C.label == "eq") & (C.margin < 0.5)),
                ("eq top station <5 km of summit", (C.label == "eq") & (C.top_station_d_summit_km < 5)), ("eq top station >=5 km", (C.label == "eq") & (C.top_station_d_summit_km >= 5)),
                ("noise", C.label == "noise"), ("px", C.label == "px")]:
    print(f"{name:32s} n={m.sum():7d}  " + "  ".join(r(C.tt[m].to_numpy(), d) for d in [3600, 6 * 3600, 86400]))
