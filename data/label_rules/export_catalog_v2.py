# Data for the labelling dashboard's "new catalog" stage (9) -> data/label_rules/catalog_v2.json, and refreshes the
# 4d progress snapshot in data/label_rules/gpu_rerun.json from data/detection_gpu/run_log.csv (the rest of that file
# needs torch + pnwstore, see export_gpu_rerun.py).
#   counts : events per year and label in data/catalog_v2 (src/associate_catalog.py, merge + energy check)
#   val    : data/catalog_v2/validation.json (src/validate_catalog.py, base = data/catalog_v2_nomerge)
#   ghost  : extra catalog events around usable PNSN events, merge vs no-merge. near = events with time in
#            [t0-100, t0+200] s minus the matched one; control = events in [t0-340, t0-140) s, scaled x1.5. Pairs of
#            PNSN events < 150 s apart that no-merge keeps as two catalog events: how many the merge collapses into one.
# amploc env, run from the repo root:
#   ~/miniconda3/envs/amploc/bin/python data/label_rules/export_catalog_v2.py
import os, json, time
import numpy as np, pandas as pd

CAT, BASE, LR = "data/catalog_v2", "data/catalog_v2_nomerge", "data/label_rules"
out = {}

# ---- counts
E = pd.read_csv(os.path.join(CAT, "events.csv"), usecols=["t", "label", "n_sta", "merged"])
E["yr"] = E.t.str[:4].astype(int)
out["years"] = {str(y): [int((g.label == c).sum()) for c in ["eq", "px", "su"]] for y, g in E.groupby("yr")}
R = pd.read_csv("data/detection_gpu/run_log.csv")
ok = R[R.status == "ok"]
out["sta_days"] = {k: int(v) for k, v in ok.tag.str[:4].value_counts().sort_index().items()}   # station-days with data
out["n"] = int(len(E)); out["n_merged"] = int(E.merged.sum())
out["n_base"] = int(sum(1 for _ in open(os.path.join(BASE, "events.csv"))) - 1)
out["n_merges"] = int(sum(1 for _ in open(os.path.join(CAT, "merges.csv"))) - 1)
out["built"] = time.strftime("%Y-%m-%d", time.gmtime(os.path.getmtime(os.path.join(CAT, "events.csv"))))

# ---- validation
out["val"] = json.load(open(os.path.join(CAT, "validation.json")))

# ---- ghost check
P = pd.read_pickle(os.path.join(LR, "pnsn_labels.pkl"))
use = ((P.etype == "eq") & (P.dist <= 75)) | ((P.etype == "px") & (P.dist >= 20) & (P.dist <= 100)) | ((P.etype == "su") & (P.dist <= 20))
t0s = np.sort(P[use].t.astype("int64").values / 1e9)

def run(cat):
    m = pd.read_csv(os.path.join(cat, "members.csv.gz"), usecols=["event_id", "tp"]).sort_values("tp")
    ev = pd.read_csv(os.path.join(cat, "events.csv"), usecols=["event_id", "t", "n_sta"])
    et = np.sort(pd.to_datetime(ev.t, format="ISO8601").astype("int64").values / 1e9)
    nst = ev.set_index("event_id").n_sta
    tp, eid = m.tp.values, m.event_id.values
    best = []
    for t0 in t0s:                                         # same matching as validate_catalog.py
        i, j = np.searchsorted(tp, t0 - 30), np.searchsorted(tp, t0 + 120, side="right")
        if j == i: best.append(-1); continue
        c = pd.Series(eid[i:j]).value_counts(); b = c[c == c.max()].index
        best.append(int(nst.loc[b].idxmax()))
    best = np.array(best)
    near = np.searchsorted(et, t0s + 200) - np.searchsorted(et, t0s - 100) - (best >= 0)
    ctrl = (np.searchsorted(et, t0s - 140) - np.searchsorted(et, t0s - 340)) * 1.5
    return best, float(near.mean()), float(ctrl.mean())

(bm, nm, cm), (bn, nn, cn) = run(CAT), run(BASE)
close = np.where(np.diff(t0s) < 150)[0]
pairs = [(i, i + 1) for i in close if min(bm[i], bm[i + 1], bn[i], bn[i + 1]) >= 0 and bn[i] != bn[i + 1]]
out["ghost"] = dict(n_pnsn=int(len(t0s)), near_base=nn, ctrl_base=cn, near=nm, ctrl=cm,
                    pairs=len(pairs), collapsed=int(sum(bm[i] == bm[j] for i, j in pairs)))
json.dump(out, open(os.path.join(LR, "catalog_v2.json"), "w"), separators=(",", ":"))
print(out["n"], out["ghost"])

# ---- 4d progress snapshot
G = json.load(open(os.path.join(LR, "gpu_rerun.json")))
G["run"].update(total=int(len(R)), done=int(len(R)), ok=int(len(ok)), detections=int(ok.n.sum()),
                last_day=R.tag.str[:8].max(), rate=round((os.path.getmtime("data/detection_gpu/run_log.csv") -
                                   pd.Timestamp(G["run"]["started"].replace(" UTC", ""), tz="UTC").timestamp()) / len(R), 2),
                failed={k: int(v) for k, v in R.status.value_counts().items() if k != "ok"},
                snapshot=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime(os.path.getmtime("data/detection_gpu/run_log.csv"))))
json.dump(G, open(os.path.join(LR, "gpu_rerun.json"), "w"), separators=(",", ":"))
print(G["run"])
