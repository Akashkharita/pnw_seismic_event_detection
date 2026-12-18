import sys, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/locate")
import amploc_fast as A
S = A.AmpLocSetup()
P = (46.860333, -121.743)
km = lambda la, lo: float(np.hypot((la - P[0]) * 111.19, (lo - P[1]) * 111.19 * np.cos(np.radians(46.85))))
DET = "CARB COPP CRBN FMW LO2 MILD OBSR OPCH PANH PARA PR03 PR04 PR05 RCM RCS RER RUSH VOIT".split()
a1 = pd.read_csv("amps_v1.csv"); a2 = pd.read_csv("amps_v2.csv")
det = lambda d: d[d.nslc.str.split(".").str[1].isin(DET)]
rows = []
def add(name, g, n5=False):
    L = A.locate_windows(g.drop_duplicates(["win", "freq", "nslc"]), S, freqs=[6])
    L = L.dropna(subset=["latitude"]) if len(L) and "latitude" in L else pd.DataFrame()
    if n5 and len(L): L = L[L.n_sta >= 5]
    if not len(L): rows.append(dict(step=name)); return
    s = A.pick_first_strongest(L, freq=6).iloc[0]; w = L[L.win == s.strongest_win].iloc[0]
    rows.append(dict(step=name, win=int(w.win), lat=w.latitude, lon=w.longitude, dep=w.depth, r2=w.residual, n_sta=int(w.n_sta), gap=w.gap, err_km=km(w.latitude, w.longitude),
                     stations=" ".join(sorted(g[(g.win == w.win) & (g.freq == 6)].nslc.str.split(".").str[1]))))
add("v1", det(a1[a1.snr > 1]))
add("1 on-time window", det(a2[(a2.win == 0) & (a2.snr > 1)]))
add("2 + SNR>=2, >=5 sta", det(a2[(a2.win == 0) & (a2.snr >= 2)]), True)
add("3 + all AmpLoc stations", a2[(a2.win == 0) & (a2.snr >= 2)], True)
add("4 + 8 windows strongest (v2)", a2[a2.snr >= 2], True)
add("x strongest of 8, no gate", a2[a2.snr > 1])
add("x all sta on-time no gate", a2[(a2.win == 0) & (a2.snr > 1)])
R = pd.DataFrame(rows); R.to_csv("ladder.csv", index=False); print(R.round(3).to_string())
