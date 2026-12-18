"""Numbers for the training-data page of the event-level classifier (dashboard/training_data): what the deployed model
(event_net.py: QuakeXNet v13 + amplitude + pickers, gradient-boosted trees) is trained on and why.

  composition   events per split, source, class and year; how many were available before the per-class cap
  events        every train / test event: class, source, year, location (ComCat for PNSN eq and px, our own
                location for curated su; PNSN su have only a distance from the summit), stations, strength
  stations      every station within 22 km: location, distance, share of training events it is in, dropped spans
  features      each feature's distribution per class in training, and its permutation importance on Test A

Run with the surface env from the repo root:
    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/export_training_data.py
        -> dashboard/training_data/data.json
"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from event_net import event_feats, N_CLS, TEST_FROM, BAD_SPANS
from pick_summit import STATIONS, km
from train import RAINIER
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import f1_score

EN, V, SU = "/data/wsd01/ak287/event_net", "/data/wsd01/ak287/quakexnet_retrain_vel", "/data/wsd01/ak287/summit_su"
OUT = "dashboard/training_data/data.json"
CL = ["eq", "px", "su"]
AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]
PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]

f = event_feats(EN, "v13")
Q = [c for c in f if c.startswith("q_")]
cols = Q + AMP + PICK
tr, A = f[f.split == "train"], f[(f.split == "test") & (f.source == "pnsn")]
y = tr.cls.map(CL.index)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))

# composition, and the pool each training class was drawn from (before the N_CLS cap)
e = pd.read_csv(os.path.join(V, "events.csv"))
e["year"] = e.onset.str[:4].astype(int)
pool = e[e.station_code.isin(RAINIER) & e.year.between(2010, TEST_FROM - 1)].groupby("cls").event_id.nunique().to_dict()
lab = pd.read_csv(os.path.join(SU, "events_labelled.csv"))
lab["year"] = lab.tref.str[:4].astype(int)
pool_cur = int(((lab.status == "su") & (lab.year < TEST_FROM)).sum())
comp = f.groupby(["split", "source", "cls", "year"]).size().rename("n").reset_index().to_dict("records")

# locations
c = pd.read_csv("/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv", low_memory=False,
                usecols=["event_id", "source_latitude_deg", "source_longitude_deg", "source_depth_km", "preferred_source_magnitude"]).drop_duplicates("event_id")
f["eid"] = f.id.str.split("_", n=1).str[1]
g = f.merge(c, left_on="eid", right_on="event_id", how="left")
cur = lab.set_index("id")
k = g.source == "curated"
g.loc[k, "source_latitude_deg"] = cur.loc[g.loc[k, "eid"], "lat"].to_numpy()
g.loc[k, "source_longitude_deg"] = cur.loc[g.loc[k, "eid"], "lon"].to_numpy()
D = pd.read_csv(os.path.join(EN, "D_loc.csv"))
D["t"] = pd.to_datetime(D.rounded_start, utc=True, format="ISO8601") + pd.Timedelta(40, "s")
g["t"] = pd.to_datetime(g.tref, utc=True, format="ISO8601")
s = g[(g.source == "pnsn") & (g.cls == "su")][["t"]].reset_index().sort_values("t")
m = pd.merge_asof(s, D.sort_values("t")[["t", "dist_from_summit_km"]], on="t", direction="nearest", tolerance=pd.Timedelta(60, "s"))
g["d"] = km(g.source_latitude_deg, g.source_longitude_deg)
g.loc[m["index"], "d"] = m.dist_from_summit_km.to_numpy()
r3 = lambda v: None if pd.isna(v) else round(float(v), 3)
events = [dict(id=r.id, cls=r.cls, src=r.source, split=r.split, year=int(r.year), lat=r3(r.source_latitude_deg),
               lon=r3(r.source_longitude_deg), dep=r3(r.source_depth_km), mag=r3(r.preferred_source_magnitude), d=r3(r.d),
               n_sta=int(r.n_sta), n10=int(r.n_snr10)) for r in g.itertuples()]

# stations: share of training events each one is in (after the dropped spans), and the dropped spans
q = pd.read_csv(os.path.join(EN, "qxn.csv")).query("model == 'v13'")
ev = pd.read_csv(os.path.join(EN, "events.csv")).set_index("id")
qt = pd.to_datetime(q.id.map(ev.tref), utc=True, format="ISO8601")
bad = np.zeros(len(q), bool)
for st, t0, t1 in BAD_SPANS:
    bad |= ((q.station == st) & (qt >= pd.Timestamp(t0, tz="UTC")) & (qt < pd.Timestamp(t1, tz="UTC"))).to_numpy()
q["year"] = qt.dt.year; q["bad"] = bad
qtr = q[q.id.isin(tr.id)]
sp = pd.read_csv(os.path.join(HERE, "..", "..", "data", "station_qc", "bad_spans.csv"))
stations = []
for ns, (la, lo, el) in STATIONS.items():
    x = qtr[qtr.station == ns]
    b = sp[sp.station == ns]
    stations.append(dict(sta=ns, lat=la, lon=lo, el=el, d=round(float(km(la, lo)), 1),
                         share=round(float((~x.bad).groupby(x.id).any().sum() / len(tr)), 3), dropped=int(x.bad.sum()),
                         years=sorted(int(v) for v in q[q.station == ns].year.unique()),
                         spans=int(len(b)), span_days=int(b.days.sum()) if len(b) else 0))

# features: per-class quantiles in training, permutation importance on test A (drop in macro F1)
qs = [.1, .25, .5, .75, .9]
dist = {col: {cl: [r3(v) for v in tr.loc[tr.cls == cl, col].quantile(qs)] for cl in CL} for col in cols}
miss = {col: {cl: round(float(tr.loc[tr.cls == cl, col].isna().mean()), 3) for cl in CL} for col in cols}
sc = lambda est, X, y_: f1_score(y_, est.predict(X), average="macro")
pi = permutation_importance(clf, A[cols], A.cls.map(CL.index), scoring=sc, n_repeats=20, random_state=0)
imp = {col: [round(float(pi.importances_mean[i]), 4), round(float(pi.importances_std[i]), 4)] for i, col in enumerate(cols)}
base = f1_score(A.cls.map(CL.index), clf.predict(A[cols]), average="macro")

out = dict(n_cls=N_CLS, test_from=TEST_FROM, pool=dict(pnsn=pool, curated_su=pool_cur), comp=comp, events=events,
           stations=sorted(stations, key=lambda s: s["d"]), dist=dist, missing=miss, imp=imp, testA_f1=round(base, 3),
           n_bad_spans=len(sp), qs=qs)
os.makedirs(os.path.dirname(OUT), exist_ok=True)
json.dump(out, open(OUT, "w"), separators=(",", ":"))
print(OUT, os.path.getsize(OUT), "bytes; test A F1", round(base, 3))
print("pool", out["pool"]); print(pd.DataFrame(stations)[["sta", "d", "share", "dropped", "spans"]].to_string(index=False))
print(sorted(imp.items(), key=lambda kv: -kv[1][0])[:10])
print("events with a location:", sum(e_["lat"] is not None for e_ in events), "of", len(events))
