"""Analyse pick_summit.py output: picker probabilities, S-P times and moveout for summit px / su / eq vs training px / su / eq.
    python src/retrain/pick_analyse.py   (writes /data/wsd01/ak287/pick_analysis/report.txt + per-event csv)
Picks count only inside tref-20 .. tref+40 s (window starts tref-60 s). S-P only where P and S prob >= 0.3."""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pick_summit import STATIONS, km

D, OUT = "/data/wsd01/ak287", "/data/wsd01/ak287/pick_analysis"
LO, HI, PTH = 40, 100, 0.3
PROB = ["a4_P", "a4_E", "stead_P", "stead_S", "volpick_P", "volpick_S"]


def clean(p):
    for c in PROB:   # prob counts only if its time is inside the window
        p[c] = p[c].where(p[c + "_t"].between(LO, HI), 0.0)
    for m in ["stead", "volpick"]:
        ok = (p[m + "_P"] >= PTH) & (p[m + "_S"] >= PTH)
        sp = p[m + "_S_t"] - p[m + "_P_t"]
        p[m + "_sp"] = sp.where(ok & (sp > 0.2) & (sp < 15))
    return p


e = pd.read_csv(f"{D}/pick_summit/events.csv"); p = clean(pd.read_csv(f"{D}/pick_summit/picks.csv"))
p = p.merge(e[["id", "lat", "lon"]], on="id")
st = pd.DataFrame(STATIONS, index=["sla", "slo", "sel"]).T
p = p.join(st, on="station")
p["dist"] = km(p.sla, p.slo, p.lat, p.lon)
p["near"] = p.dist <= 10
et = pd.read_csv(f"{D}/pick_train/events.csv"); pt = clean(pd.read_csv(f"{D}/pick_train/picks.csv")).merge(et[["id", "sp_true", "dist_km"]], on="id")

L = []
pr = lambda *a: L.append(" ".join(str(x) for x in a))
q = lambda s: f"{s.median():.2f} [{s.quantile(.25):.2f},{s.quantile(.75):.2f}] n={s.notna().sum()}"

pr("== 1. Picker max prob, station level (summit: stations <=10 km from event; train: own trace). median [IQR]")
for g, x in list(p[p.near].groupby("group")) + list(pt.groupby("group")):
    pr(f"{g:10s}", " ".join(f"{c}={x[c].median():.2f}" for c in PROB),
       f"| P&S both>=.3 (volpick) {((x.volpick_P >= PTH) & (x.volpick_S >= PTH)).mean():.2f}",
       f"| a4 E>P {(x.a4_E > x.a4_P).mean():.2f}")

pr("\n== 2. Event level (summit): share of near stations with volpick P&S>=.3, median S-P, n stations with S-P")
ev = p[p.near].groupby(["group", "id"]).agg(n=("station", "size"), ps=("volpick_sp", lambda s: s.notna().mean()),
                                             sp=("volpick_sp", "median"), sp_st=("stead_sp", "median"),
                                             aP=("a4_P", "max"), aE=("a4_E", "max"), vP=("volpick_P", "max"), vS=("volpick_S", "max")).reset_index()
ev.to_csv(f"{OUT}/events_summary.csv", index=False)
for g, x in ev.groupby("group"):
    pr(f"{g:10s} n_ev={len(x)} near_sta={x.n.median():.0f} share_PS={q(x.ps)} S-P={q(x.sp)} maxS={q(x.vS)} maxE={q(x.aE)}")

pr("\n== 3. S-P vs distance (volpick, summit). Slope s/km ~ 1/Vs-1/Vp (~0.08 for Vp 6, Vs 3.5 at depth); intercept ~ depth term")
for g, x in p[p.near].dropna(subset=["volpick_sp"]).groupby("group"):
    a, b = np.polyfit(x.dist, x.volpick_sp, 1)
    pr(f"{g:10s} n={len(x)} S-P = {b:.2f} + {a:.3f}*dist   " +
       " ".join(f"{lo}-{lo+3}km:{x[x.dist.between(lo, lo+3)].volpick_sp.median():.2f}" for lo in [0, 3, 6, 9]))

pr("\n== 4. Training traces: picked S-P vs analyst S-P (volpick), and true S-P by class")
for g, x in pt.groupby("group"):
    ok = x.volpick_sp.notna()
    pr(f"{g:10s} true S-P {q(x.sp_true)} | picked found {ok.mean():.2f}, |err| med {(x.volpick_sp - x.sp_true)[ok].abs().median():.2f} s | dist {q(x.dist_km)}")

pr("\n== 5. P moveout across near stations (summit): apparent velocity from fit of a4/volpick P time vs dist (P>=.3, >=4 sta)")
for m in ["volpick_P", "a4_P"]:
    rows = []
    for (g, i), x in p[p.near & (p[m] >= PTH)].groupby(["group", "id"]):
        if len(x) >= 4 and np.ptp(x.dist.values) > 2:
            a, b = np.polyfit(x.dist, x[m + "_t"], 1)
            rows.append((g, a, np.corrcoef(x.dist, x[m + "_t"])[0, 1]))
    r = pd.DataFrame(rows, columns=["group", "slow", "r"])
    for g, x in r.groupby("group"):
        pr(f"{m:10s} {g:10s} n_ev={len(x)} slowness s/km {q(x.slow)} -> v {1/x.slow.median():.2f} km/s  corr {q(x.r)}")

open(f"{OUT}/report.txt", "w").write("\n".join(L) + "\n"); print("\n".join(L))
