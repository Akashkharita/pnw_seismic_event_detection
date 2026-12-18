import sys, warnings; warnings.filterwarnings("ignore"); sys.path.insert(0, ".")
import pandas as pd
from event_classifier import load, fetch_iris, classify_station
D = "/data/wsd01/ak287/relabel_v3/days/2020-07-28"
ev = pd.read_csv(f"{D}/events.csv"); q = pd.read_csv(f"{D}/qxn.csv").query("model=='v13'")
m, prep = load("v13")
for eid in ev.id[:3]:
    tref = ev.set_index("id").tref[eid]
    for r in q[q.id == eid].head(4).itertuples():
        net, sta = r.station.split(".")
        p = classify_station(m, prep, fetch_iris(net, sta, tref), tref)
        print(eid, r.station, "catalog", [r.p_eq, r.p_px, r.p_no, r.p_su], "now", None if p is None else [p[c] for c in ["eq","px","no","su"]], flush=True)
