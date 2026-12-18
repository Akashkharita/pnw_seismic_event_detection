"""Summit gate: px share px/(px+su) and su counts per station, over the station-days every run covers.

python src/retrain/gate_compare.py v6 v8 v10 v11     (v3 = data/detection_gpu, always included)
"""
import os, sys, glob
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
dirs = {"v3": os.path.join(ROOT, "data", "detection_gpu")}
dirs.update({v: f"/data/wsd01/ak287/gate_{v}" for v in sys.argv[1:]})
files = {v: {os.path.basename(f): f for f in glob.glob(os.path.join(d, "*", "*_events.csv"))} for v, d in dirs.items()}
common = set.intersection(*[set(files[v]) for v in sys.argv[1:]]) & set(files["v3"])
print(len(common), "common station-days")
rows = []
for v in dirs:
    df = pd.concat([pd.read_csv(files[v][k], usecols=["station", "class"]) for k in sorted(common)])
    c = df.groupby(["station", "class"]).size().unstack(fill_value=0)
    for s, r in list(c.iterrows()) + [("ALL", c.sum())]:
        rows.append(dict(model=v, station=s, su=int(r.get("su", 0)), px=int(r.get("px", 0)), eq=int(r.get("eq", 0)),
                         px_share=round(r.get("px", 0) / max(r.get("px", 0) + r.get("su", 0), 1), 2)))
t = pd.DataFrame(rows)
print(t.pivot(index="station", columns="model", values="px_share").to_string())
print(t.pivot(index="station", columns="model", values="su").to_string())
