"""Picker-based check of the summit_su.py labels, using measures the label rule does not use: P moveout (apparent
velocity from volpick and PhaseNet-stead P times vs distance), the S-P vs distance slope, and the PhaseNet-stead P&S
share (the rule uses volpick S and surfcat E counts only). Reference: PNSN summit earthquakes from pick_summit.
    ~/miniconda3/envs/surface/bin/python src/retrain/summit_su_confirm.py  -> /data/wsd01/ak287/summit_su/confirm.txt
"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pick_summit import STATIONS, km

D = "/data/wsd01/ak287"
LO, HI, PTH = 40, 100, 0.3
st = pd.DataFrame(STATIONS, index=["sla", "slo", "sel"]).T


def load(d, ev, bucket):
    p = pd.read_csv(f"{d}/picks.csv")
    for c in ["volpick_P", "volpick_S", "stead_P", "stead_S"]:
        p[c] = p[c].where(p[c + "_t"].between(LO, HI), 0.0)
    p = p.merge(ev[["id", "lat", "lon", "bucket"]], on="id").join(st, on="station")
    p["dist"] = km(p.sla, p.slo, p.lat, p.lon)
    p = p[p.station.isin([k for k, v in STATIONS.items() if km(v[0], v[1]) <= 15])]
    for m in ["volpick", "stead"]:
        ok = (p[m + "_P"] >= PTH) & (p[m + "_S"] >= PTH)
        sp = p[m + "_S_t"] - p[m + "_P_t"]
        p[m + "_sp"] = sp.where(ok & (sp > 0.2) & (sp < 15))
    return p


e1 = pd.read_csv(f"{D}/summit_su/events_labelled.csv")
e1["bucket"] = e1.group.str[3:] + "->" + e1.status
e0 = pd.read_csv(f"{D}/pick_summit/events.csv")
e0 = e0[e0.group == "summit_eq"].assign(bucket="PNSN eq (reference)")
P = pd.concat([load(f"{D}/pick_summit", e0, None), load(f"{D}/summit_su", e1, None)])
order = ["PNSN eq (reference)", "px->eq_like", "su->eq_like", "px->su", "su->su", "px->weak", "su->weak"]

L = ["Measures NOT used by the label rule. Stations <= 15 km of the summit, picks inside tref-20..+40 s.",
     "stead_PS = share of stations with PhaseNet-stead P and S >= 0.3; S-P slope = pooled least-squares of volpick S-P on distance;",
     "v_app = 1 / median per-event slope of P time on distance (events with P >= 0.3 at >= 4 stations spanning > 2 km), corr = median fit r.\n"]
L.append(f"{'bucket':22s} {'events':>6s} {'stead_PS':>8s} {'SP_slope':>8s} {'SP_int':>6s} | {'v_app volpick':>13s} {'corr':>5s} {'n':>5s} | {'v_app stead':>11s} {'corr':>5s} {'n':>5s}")
for b in order:
    x = P[P.bucket == b]
    if not len(x):
        continue
    sps = ((x.stead_P >= PTH) & (x.stead_S >= PTH)).mean()
    s = x.dropna(subset=["volpick_sp"])
    a, c = np.polyfit(s.dist, s.volpick_sp, 1) if len(s) > 10 else (np.nan, np.nan)
    row = f"{b:22s} {x.id.nunique():6d} {sps:8.2f} {a:8.3f} {c:6.2f}"
    for m in ["volpick_P", "stead_P"]:
        sl, r = [], []
        for _, y in x[x[m] >= PTH].groupby("id"):
            if len(y) >= 4 and np.ptp(y.dist.values) > 2:
                sl.append(np.polyfit(y.dist, y[m + "_t"], 1)[0]); r.append(np.corrcoef(y.dist, y[m + "_t"])[0, 1])
        v = 1 / np.median(sl) if sl else np.nan
        row += f" | {v:13.2f} {np.median(r) if r else np.nan:5.2f} {len(sl):5d}"
    L.append(row)
open(f"{D}/summit_su/confirm.txt", "w").write("\n".join(L) + "\n")
print("\n".join(L))
