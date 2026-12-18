"""Does relabel_stream.py give the same per-station values, features and labels as the per-event path
(event_net fetch -> pick_summit pick -> event_net qxn) on the same events? Also: timing and labels of the day.
usage: OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/relabel_check.py /data/wsd01/ak287/relabel 2022-01-19"""
import os, sys, json
os.environ.setdefault("OMP_NUM_THREADS", "4")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from event_net import event_feats

out, day = sys.argv[1], sys.argv[2]
S, C = os.path.join(out, "days", day), os.path.join(out, f"check_{day}")
CL = ["eq", "px", "su"]
ids = pd.read_csv(os.path.join(C, "events.csv")).id

q = pd.read_csv(os.path.join(S, "qxn.csv")).merge(pd.read_csv(os.path.join(C, "qxn.csv")), on=["id", "station", "model"], suffixes=("_s", "_o"), how="outer", indicator=True)
q = q[q.id.isin(ids)]
print("qxn event-stations:", q._merge.value_counts().to_dict())
q = q[q._merge == "both"]
for c in ["amp", "snr_db", "p_eq", "p_px", "p_su", "p_no"]:
    d = q[c + "_s"] - q[c + "_o"] if c != "amp" else np.log10(q.amp_s / q.amp_o)
    print(f"  {c:7s} max |diff| {np.abs(d).max():.4g}  p99 {np.abs(d).quantile(.99):.4g}" + (" (log10 ratio)" if c == "amp" else ""))

p = pd.read_csv(os.path.join(S, "picks.csv")).merge(pd.read_csv(os.path.join(C, "picks.csv")), on=["id", "station"], suffixes=("_s", "_o"), how="outer", indicator=True)
p = p[p.id.isin(ids)]
print("pick event-stations:", p._merge.value_counts().to_dict())
p = p[p._merge == "both"]
for c in ["a4_P", "a4_E", "stead_P", "stead_S", "volpick_P", "volpick_S"]:
    dv, dt = np.abs(p[c + "_s"] - p[c + "_o"]), np.abs(p[c + "_t_s"] - p[c + "_t_o"])
    print(f"  {c:9s} prob max |diff| {dv.max():.4g}  time |diff| > 0.05 s: {(dt > 0.05).sum()} of {len(p)}")

f = event_feats("/data/wsd01/ak287/event_net", "v13")
cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det",
                                                 "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
tr = f[f.split == "train"]; y = tr.cls.map(CL.index)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
es, eo = event_feats(S, "v13"), event_feats(C, "v13")
es["new"] = np.array(CL)[clf.predict(es[cols])]; eo["new"] = np.array(CL)[clf.predict(eo[cols])]
m = es.merge(eo, on="id", suffixes=("_s", "_o"))
print(f"\nevents compared: {len(m)}; same label: {(m.new_s == m.new_o).sum()}")
for c in cols:
    a, b = m[c + "_s"], m[c + "_o"]
    k = ~(a.isna() & b.isna())
    n = int((~np.isclose(a[k], b[k], rtol=1e-3, atol=1e-3, equal_nan=False)).sum())
    if n:
        print(f"  feature {c}: differs in {n} events (max |diff| {np.nanmax(np.abs(a - b)):.3g})")
print(m.loc[m.new_s != m.new_o, ["id", "new_s", "new_o", "n_sta_s", "n_sta_o"]].to_string() if (m.new_s != m.new_o).any() else "")

print("\nday:", json.load(open(os.path.join(S, "timing.json"))))
print("labels of the day (rows: catalog_v2, cols: new):\n" + pd.crosstab(es.v2_label, es.new, margins=True).to_string())
