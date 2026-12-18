"""Data for the Q&A card on where to place the onset window: envelope picks of three real groups from Wes's week
(13-19 Nov 2026) where 'first' and 'best' placement disagree, plus the 6-variant score table (tau_grid.json).
  ~/miniconda3/envs/surface/bin/python dashboard/qa/build_window.py
"""
import sys, json
import numpy as np, pandas as pd
R0 = "/home/ak287/pnw_seismic_event_detection"; sys.path.insert(0, f"{R0}/src/stations")
import event_split as ES
W2 = "/data/wsd01/ak287/helicorder_sel"; ENV = "/data/wsd01/ak287/helicorder/env"
E = pd.read_csv(f"{W2}/catalog16/events.csv").set_index("event_id")
CASES = [(1083, "2026-11-16 00:49:25", "15 s alone cuts this event in two"),
         (873, "2026-11-15 09:23:00", "Starting at the first onset cuts this in two"),
         (504, "2026-11-14 04:47:38", "15 s alone: an early STAR onset steals the start")]
out = []
for gid, wes, title in CASES:
    r = E.loc[gid]; stas = r.stations.split(",")
    a = pd.Timestamp(r.t_first).timestamp() - ES.PRE_S; b = pd.Timestamp(r.t_last).timestamp() + ES.POST_S
    rows = [dict(sta=s.split(".")[1], picks=[[round(t - a, 1), round(z, 1)] for t, z in ES.picks(ENV, s, a, b)]) for s in stas]
    rows = [x for x in rows if x["picks"]]
    rows.sort(key=lambda x: min(p[0] for p in x["picks"]))
    runs = {}
    for mode, tau in [("first", 12), ("first", 15), ("best", 12), ("best", 15)]:
        ES.MODE, ES.TAU = mode, float(tau)
        G = ES.split_group((gid, stas, a, b, ENV))
        runs[f"{mode}{tau}"] = [dict(onset=round(g["onset"] - a, 1), stations=[x.split(".")[1] for x in g["stations"].split(",")]) for g in G if g["n_core"]]
    out.append(dict(id=int(gid), title=title, runs=runs, wes=round(pd.Timestamp(wes, tz="UTC").timestamp() - a, 1), wes_utc=wes,
                    span=round(b - a, 1), stations=rows))
grid = json.load(open(f"{R0}/dashboard/qa/data/tau_grid.json"))
json.dump(dict(cases=out, grid=grid), open(f"{R0}/dashboard/qa/data/window.json", "w"), separators=(",", ":"))
for c in out: print(c["wes_utc"], c["runs"])
