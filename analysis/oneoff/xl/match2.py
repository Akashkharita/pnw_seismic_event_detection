# Wes labels vs. the week's events: all 33 stations vs. the selected 17. Shifted-time null for each.
import sys, pandas as pd, numpy as np
d = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/pensive_labels_20261123.csv", parse_dates=["Signal Start (UTC)"])
w = d[d.Subnet == "Rainier"].copy(); w["t"] = w["Signal Start (UTC)"].dt.tz_localize("UTC"); w = w[(w.t >= "2026-11-13") & (w.t < "2026-11-20")]
w["cls"] = np.where(w.Label == "eq", "eq", "surface")
def load(p):
    E = pd.read_csv(p); E["a"] = pd.to_datetime(E.t_first, utc=True, format="ISO8601") - pd.Timedelta(30, "s")
    E["b"] = pd.to_datetime(E.t_last, utc=True, format="ISO8601") + pd.Timedelta(40, "s"); return E
def match(E, times):
    out = []
    for t in times:
        m = E[(E.a <= t) & (E.b >= t)]
        out.append(m.sort_values("n_sta", ascending=False).iloc[0] if len(m) else None)
    return out
for name, p in [("all 33", "/data/wsd01/ak287/helicorder/catalog/events.csv"), ("selected 17", "/data/wsd01/ak287/helicorder_sel/catalog/events.csv")]:
    E = load(p); hits = match(E, w.t)
    ns = np.array([h.n_sta if h is not None else 0 for h in hits])
    print(f"\n== {name}: {len(E)} events; n_sta of matched Wes events: {np.percentile(ns[ns > 0], [0, 10, 50]).round(1)}, unmatched {np.sum(ns == 0)}")
    ids = {h.event_id for h in hits if h is not None}
    for k in [3, 4, 5, 6, 8, 10]:
        kept = (E.n_sta >= k).sum()
        got = int(np.sum(ns >= k))
        null = np.mean([np.sum(np.array([h.n_sta if h is not None else 0 for h in match(E, w.t + pd.Timedelta(s, "min"))]) >= k) for s in (-13, -7, 7, 13)])
        print(f"  n_sta >= {k:2d}: keep {kept:5d} events; Wes events caught {got:2d}/84 (chance {null:4.1f}); "
              f"surface {int(np.sum((ns >= k) & (w.cls.values == 'surface')))}/64, eq {int(np.sum((ns >= k) & (w.cls.values == 'eq')))}/20")
print("\n-- selected 17, events with n_sta >= 8 that Wes did not label --")
E = load("/data/wsd01/ak287/helicorder_sel/catalog/events.csv"); hits = match(E, w.t); ids = {h.event_id for h in hits if h is not None}
X = E[(E.n_sta >= 8) & ~E.event_id.isin(ids)].copy()
print(len(X), "stage-1 labels:", X.label.value_counts().to_dict())
t = pd.to_datetime(X.t, utc=True, format="ISO8601").dt.tz_convert("US/Pacific")
print("by local hour (0-23):", np.bincount(t.dt.hour, minlength=24).tolist())
print("by day:", t.dt.date.value_counts().sort_index().to_dict())
print("n_sta:", X.n_sta.value_counts().sort_index().to_dict())
X[["event_id", "t", "n_sta", "label", "stations"]].to_csv("sel17_nonwes_n8.csv", index=False)
