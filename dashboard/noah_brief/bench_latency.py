"""Real-time latency and association cost for the implementation section (amploc env).
For 30 random days (2019-2022) of the 16 v3 stations: associate the day's detections (associate_catalog.assoc/events,
no merge), time it, and for every event measure when it could be closed in real time:
  last voting detection's end (te: first window centre whose smoothed probability fell below 0.15)
  + 50 s (that window's second half must have arrived) + 20 s (the 5-step moving average looks 2 steps ahead),
relative to the event onset of catalog_v3 (catalog_split onset). Prints percentiles."""
import os, sys, time, glob
import numpy as np, pandas as pd
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "../../src"))
import associate_catalog as A
S16 = "UW.STAR UW.RCM UW.RCS CC.OBSR UW.RER CC.PANH UW.LON UW.FMW CC.MILD CC.PARA CC.COPP CC.PR05 CC.RUSH CC.PR04 CC.OPCH CC.LONR".split()
DET = os.path.join(H, "../../data/detection_gpu")
rng = np.random.default_rng(0)
days = pd.to_datetime(rng.choice(pd.date_range("2019-01-01", "2022-12-31").astype(str), 30, replace=False))
C = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_split/events.csv", usecols=["t", "onset", "n_sta"])
C["tp"] = pd.to_datetime(C.t, format="ISO8601", utc=True).astype("int64") / 1e9
C["on"] = pd.to_numeric(C.onset, errors="coerce")
C = C.sort_values("tp")
lat, nsta, tass, nev, lat_all = [], [], [], [], []
for d in days:
    tag = d.strftime("%Y%m%d"); parts = []
    for s in S16:
        f = os.path.join(DET, str(d.year), f"{s}_{tag}_0000_{tag}_2359_events.csv")
        if os.path.exists(f):
            x = pd.read_csv(f)
            if len(x):
                parts.append(pd.DataFrame(dict(sta=s, cls=x["class"], ts=pd.to_datetime(x.start_time, utc=True).astype("int64") / 1e9,
                                               tp=pd.to_datetime(x.peak_time, utc=True).astype("int64") / 1e9,
                                               te=pd.to_datetime(x.end_time, utc=True).astype("int64") / 1e9, mx=x.max_prob, snr=x.snr)))
    if not parts:
        continue
    dd = pd.concat(parts, ignore_index=True)
    a0 = time.time(); a = A.assoc(dd); E, v = A.events(a); tass.append(time.time() - a0); nev.append(len(E))
    close = v.groupby("cid").te.max() + 70
    E["close"] = E.cid.map(close); E["tp"] = E.t.astype("int64") / 1e9
    E["anchor"] = E.t_first.astype("int64") / 1e9
    lat_all.append(pd.DataFrame(dict(wait=E.close - (E.tp - 25), fixed=(E.anchor + 80 + 70) - (E.tp - 25), n=E.n_sta)))
    m = pd.merge_asof(E.sort_values("tp"), C[["tp", "on"]], on="tp", direction="nearest", tolerance=5.0).dropna(subset=["on"])
    lat += list(m.close - m.on); nsta += list(m.n_sta)
lat, nsta = np.array(lat), np.array(nsta)
print(f"days {len(tass)}, events {sum(nev)}, matched {len(lat)}; association {np.median(tass):.2f} s per day (max {max(tass):.2f})")
for nm, k in [("all", nsta >= 3), ("3-4 sta", nsta <= 4), (">=8 sta", nsta >= 8)]:
    print(nm, "n", k.sum(), "close after onset, s: p10/50/90/99", np.round(np.percentile(lat[k], [10, 50, 90, 99])).tolist())
L = pd.concat(lat_all)
for c in ["wait", "fixed"]:
    print("all events, onset = median peak - 25 s:", c, "n", len(L), "p10/50/90/99", np.round(np.percentile(L[c], [10, 50, 90, 99])).tolist())
m = (lat - 0)
print("matched-onset check, wait rule: median", np.median(lat))
L.to_csv(os.path.join(H, "latency.csv"), index=False)
