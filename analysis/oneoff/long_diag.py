import sys, os, numpy as np, pandas as pd, warnings
from multiprocessing import Pool
sys.path.insert(0, "src/subtype"); import loud_infra as LI
warnings.filterwarnings("ignore")
O = "/data/wsd01/ak287/subtype/infra_scan/long70"
E = pd.read_csv(f"{O}/events.csv")
def one(r):
    p = f"{O}/wave/{r['id']}.npz"
    if not os.path.exists(p): return []
    S = np.load(p, allow_pickle=True)["sites"].item(); out = []
    for q, s in S.items():
        b = LI.array_baz(s, r["s_t"], r["tail"]) or {}
        out.append(dict(id=r["id"], sta=q, d=s["d"], dur=r["dur"], **b))
    return out
with Pool(12) as P: R = [x for o in P.map(one, E.to_dict("records")) for x in o]
R = pd.DataFrame(R); R.to_csv(sys.argv[1], index=False)
print(len(R), "array-events;", R.id.nunique(), "events")
print("n windows:", R.n.describe().round(1).to_dict())
print("arrays with >=4 windows:", (R.n >= 4).sum(), " of those spread<=15:", ((R.n >= 4) & (R.spread <= 15)).sum(), " <=25:", ((R.n >= 4) & (R.spread <= 25)).sum())
g = R[(R.n >= 4)].groupby("id").size(); print("events with >=2 arrays >=4 win:", (g >= 2).sum())
g = R[(R.n >= 4) & (R.spread <= 25)].groupby("id").size(); print("events with >=2 arrays (spread<=25):", (g >= 2).sum())
print(R[R.n >= 4].groupby("sta").size().sort_values(ascending=False).head(12).to_dict())
