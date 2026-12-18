"""Surface-event location accuracy against ESEC (independently located Rainier mass movements, 2010-2025), every
catalog location method. ESEC event -> catalog_v2 event whose onset (t - 25 s) is within -60..+150 s of the ESEC start
(the esec_check search window), largest n_sta. Locations from the catalog location run (/data/wsd01/ak287/locate/days).
Truth = ESEC latitude/longitude (source area; locuncertKm in the table). Debris flows / outburst floods are reported
separately: their seismic source moves down-channel, so one point is a poor reference.
  ~/miniconda3/envs/surface/bin/python src/locate/esec_truth.py
"""
import os
import numpy as np, pandas as pd

R0 = "/home/ak287/pnw_seismic_event_detection"
LOC = "/data/wsd01/ak287/locate/days"
M = ["enveloc", "onset_median", "a4", "env_onset", "amp_max_snr2", "amp_first_snr2", "amp_max", "centroid_median"]
km = lambda la, lo, la0, lo0: np.hypot((la - la0) * 111.19, (lo - lo0) * 111.19 * np.cos(np.radians(46.85)))

e = pd.read_csv(f"{R0}/src/mount_rainier_events_from_esec.txt", sep="|")
e["t"] = pd.to_datetime(e.starttime, format="%Y_%m_%d %H%M%S", utc=True)
e = e[e.t >= "2010-01-01"].copy()
e["flow"] = e.type.str.contains("flow|flood")
c = pd.read_csv(f"{R0}/data/catalog_v2/events.csv", usecols=["event_id", "t", "n_sta", "label"])
c["t"] = pd.to_datetime(c.t, utc=True, format="ISO8601"); c = c.sort_values("t")
f = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "lat", "lon"]) if os.path.exists("/data/wsd01/ak287/final/catalog.parquet") else None
rows = []
for r in e.itertuples():
    on = c.t - pd.Timedelta(25, "s")
    m = c[(on >= r.t - pd.Timedelta(60, "s")) & (on <= r.t + pd.Timedelta(150, "s"))]
    d = dict(eventid=r.eventid, t=r.t, name=r.name, type=r.type, flow=r.flow, unc_km=r.locuncertKm, lat0=r.latitude, lon0=r.longitude)
    if len(m):
        x = m.loc[m.n_sta.idxmax()]; vid = f"v2_{int(x.event_id)}"; d.update(id=vid, n_sta=int(x.n_sta), label=x.label)
        L = []
        for day in {x.t.strftime("%Y-%m-%d"), (x.t - pd.Timedelta(1, "D")).strftime("%Y-%m-%d")}:
            p = f"{LOC}/{day}/locations.csv"
            if os.path.exists(p):
                L.append(pd.read_csv(p))
        L = pd.concat(L) if L else pd.DataFrame(columns=["id"])
        L = L[L.id == vid]
        for k in M:
            if len(L) and f"{k}_lat" in L and pd.notna(L[f"{k}_lat"].iloc[0]):
                d[k] = km(L[f"{k}_lat"].iloc[0], L[f"{k}_lon"].iloc[0], r.latitude, r.longitude)
        if f is not None and (f.id == vid).any():
            g = f[f.id == vid].iloc[0]; d["catalog"] = km(g.lat, g.lon, r.latitude, r.longitude) if pd.notna(g.lat) else np.nan
    rows.append(d)
R = pd.DataFrame(rows)
os.makedirs("/data/wsd01/ak287/locate/esec_truth", exist_ok=True)
R.to_csv("/data/wsd01/ak287/locate/esec_truth/errors.csv", index=False)
pd.set_option("display.width", 250)
cols = ["catalog"] + M
print(f"{len(R)} ESEC Rainier events since 2010; matched to the catalog: {R.id.notna().sum()}")
print(R[["eventid", "t", "type", "unc_km", "n_sta", "label"] + [k for k in cols if k in R]].round(1).to_string(index=False))
for tag, s in [("mass movements (no flows)", R[~R.flow]), ("debris flows / outburst floods", R[R.flow])]:
    print(f"\n{tag}: median / 75th pct error km (n located)")
    print(pd.DataFrame({k: [s[k].median(), s[k].quantile(.75), s[k].notna().sum()] for k in cols if k in s}, index=["median", "p75", "n"]).round(2).to_string())
