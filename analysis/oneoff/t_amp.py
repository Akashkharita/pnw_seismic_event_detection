import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/locate")
import amploc_fast as A
S = A.AmpLocSetup()
d = "/data/wsd01/ak287/locate/days/2022-08-10/"
loc = pd.read_csv(d + "locations.csv"); am = pd.read_csv(d + "amps.csv")
rng = np.random.default_rng(0); t = time.time(); n = 0
for r in loc.dropna(subset=["amp_max_lat"]).head(15).itertuples():
    g = am[(am.id == r.id) & (am.win == r.amp_max_win) & (am.freq == 6)].drop_duplicates("nslc")
    f = A.fit_window(g.nslc.values, g.amp.values, S, 6)
    ok = 0; ds = []
    for _ in range(100):
        k = rng.choice(len(g), len(g), replace=True)
        q = A.fit_window(g.nslc.values[k], g.amp.values[k], S, 6)
        if q and "latitude" in q: ds.append(A.epi_km(np.array([q["latitude"]]), np.array([q["longitude"]]), np.array([f["latitude"]]), np.array([f["longitude"]])).ravel()[0])
    n += 1; print(r.id, len(g), round(f["latitude"], 4), r.amp_max_lat, len(ds), np.round(np.percentile(ds, [50, 90]), 2) if ds else None)
print((time.time() - t) / n, "s/event")
