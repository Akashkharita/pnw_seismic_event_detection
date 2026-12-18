# Are the small events before St Helens snow avalanches storm/noise driven? Compare su and non-su ("other") rises,
# and the share of su events seen by only 2 stations (weak, noise-like) before vs background.
import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/helens")
import helens as h
G = pd.read_parquet(h.W + "/events.parquet"); G = G[G.snr >= 6]
T = pd.read_csv(h.OUT + "/targets.csv"); T["t0"] = pd.to_datetime(T.t0, utc=True, format="ISO8601")
t0s = T.t0.astype("int64").to_numpy() / 1e9
iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - h.GAP * 86400)) for t in t0s])
rng = np.random.default_rng(0)
for kind in ["avalanche", "largest PNSN su", "debris flow / lahar"]:
    sel = (T.kind == kind).to_numpy() & iso
    print(f"\n{kind} (isolated, n={sel.sum()})")
    for lab in ["su", "other"]:
        tt = np.sort(G[G.label == lab].t.to_numpy())
        def r(ts, d):
            n = sum(np.searchsorted(tt, t - h.GAP * 86400) - np.searchsorted(tt, t - d) for t in ts)
            e = sum((np.searchsorted(tt, t + h.BG[1] * 86400) - np.searchsorted(tt, t + h.BG[0] * 86400)) / (h.BG[1] - h.BG[0]) * d / 86400 for t in ts)
            return n / e if e else np.nan
        print(f"  {lab:5s} 1 h x{r(t0s[sel], 3600):.2f}  6 h x{r(t0s[sel], 6*3600):.2f}  24 h x{r(t0s[sel], 86400):.2f}")
    su = G[G.label == "su"]; tt = su.t.to_numpy(); ns = su.n_sta.to_numpy()
    pre = np.concatenate([ns[(tt >= t - 6*3600) & (tt < t - h.GAP*86400)] for t in t0s[sel]])
    bg = np.concatenate([ns[(tt >= t + h.BG[0]*86400) & (tt < t + h.BG[1]*86400)] for t in t0s[sel]])
    print(f"  su seen by only 2 stations: 6 h before {np.mean(pre == 2):.0%} (n {len(pre)}), background {np.mean(bg == 2):.0%}; month {T.t0[sel].dt.month.value_counts().sort_index().to_dict()}")
