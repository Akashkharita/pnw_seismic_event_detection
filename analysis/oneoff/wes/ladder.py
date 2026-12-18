# AmpLoc on uw62169196: reproduce v1, then add each v2 change one at a time. -> ladder.csv, amps_*.csv
import sys, numpy as np, pandas as pd, obspy, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/locate")
import amploc_fast as A
from obspy import UTCDateTime as T
S = A.AmpLocSetup()
st = obspy.read("raw.mseed")
P = (46.860333, -121.743)
km = lambda la, lo: float(np.hypot((la - P[0]) * 111.19, (lo - P[1]) * 111.19 * np.cos(np.radians(46.85))))
V1 = T("2025-08-11T09:02:45"); V2 = T("2025-08-11T09:03:50")
a1 = A.amploc_amplitudes(st, [V1], S); a1.to_csv("amps_v1.csv", index=False)
a2 = A.amploc_amplitudes(st, [V2 + 15 * k for k in range(8)], S); a2.to_csv("amps_v2.csv", index=False)
rows = []
def add(name, g):
    g = g.drop_duplicates(["win", "freq", "nslc"])
    L = A.locate_windows(g, S, freqs=[6])
    L = L.dropna(subset=["latitude"]) if len(L) else L
    if name.startswith("C"):
        L = L[L.n_sta >= 5]
    if not len(L):
        rows.append(dict(step=name)); return
    s = A.pick_first_strongest(L, freq=6).iloc[0]
    w = L[L.win == s.strongest_win].iloc[0]
    rows.append(dict(step=name, win=int(w.win), lat=w.latitude, lon=w.longitude, r2=w.residual, n_sta=int(w.n_sta), gap=w.gap,
                     err_km=km(w.latitude, w.longitude)))
add("v1 as run: window 09:02:45, stations SNR > 1", a1[a1.snr > 1.0])
add("A: window on the event onset (09:03:50), SNR > 1", a2[(a2.win == 0) & (a2.snr > 1.0)])
add("B: + 8 windows, keep the strongest", a2[a2.snr > 1.0])
add("C: + stations SNR >= 2, >= 5 of them", a2[a2.snr >= 2])
R = pd.DataFrame(rows); R.to_csv("ladder.csv", index=False); print(R.round(3).to_string())
print(a1[a1.freq == 6].sort_values("snr", ascending=False)[["nslc", "amp", "snr", "corr"]].head(12).round(9).to_string())
print(a2[(a2.freq == 6) & (a2.win == 0)].sort_values("snr", ascending=False)[["nslc", "amp", "snr", "corr"]].round(9).to_string())
