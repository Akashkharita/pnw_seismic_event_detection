import sys, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
import pandas as pd, numpy as np
from event_net import event_feats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
f = event_feats("/data/wsd01/ak287/event_net", "v13"); sm = event_feats("/data/wsd01/ak287/event_net_summit", "v13")
Q = [c for c in f if c.startswith("q_")]
PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
CL = ["eq", "px", "su"]
b = lambda d: pd.cut(d.n_snr10, [-1, 3, 7, 99], labels=["weak", "mid", "strong"]).astype(str)
def wts(d, mode):
    k = d.cls if mode == "cls" else d.cls + "_" + b(d)
    return (1 / k.map(k.value_counts())).to_numpy()
def run(tr, cols, mode):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], tr.cls.map(CL.index), sample_weight=wts(tr, mode))
pn = f[f.source == "pnsn"].copy(); allf = f.copy()
R = []
for fs, cols in {"with n10/n_det": Q + PICK + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"],
                 "no strength feats": Q + PICK + ["top_d_summit", "amp_decay", "amp_corr"]}.items():
    for mode in ["cls", "cls x snr-bin"]:
        tr = f[f.split == "train"]; A = f[(f.split == "test") & (f.source == "pnsn")]
        clf = run(tr, cols, mode); pa = np.array(CL)[clf.predict(A[cols])]; pb = np.array(CL)[clf.predict(sm[cols])]
        # leave-one-year-out over every event (more weak eq): train on other years
        cv = pd.Series(index=allf.index, dtype=object)
        for yr in sorted(allf.year.unique()):
            k = allf.year == yr
            cv[k] = np.array(CL)[run(allf[~k & (allf.split == "train") | ~k & (allf.year >= 2021)], cols, mode).predict(allf.loc[k, cols])]
        r = dict(features=fs, weights=mode, A_f1=round(f1_score(A.cls, pa, average="macro"), 3))
        Ab = b(A).to_numpy(); 
        for bb in ["weak", "mid", "strong"]:
            k = (A.cls == "eq").to_numpy() & (Ab == bb); r[f"A eq->su {bb} (n={k.sum()})"] = round((pa[k] == "su").mean(), 3)
        cb = b(allf).to_numpy(); P = allf[allf.source == "pnsn"]
        for c in ["eq", "su", "px"]:
            for bb in ["weak", "mid"]:
                k = (allf.cls == c).to_numpy() & (cb == bb) & (allf.source == "pnsn").to_numpy()
                r[f"CV pnsn {c} recall {bb} (n={k.sum()})"] = round((cv[k] == c).mean(), 3)
        k = (allf.source == "curated").to_numpy(); r["CV curated su->px"] = round((cv[k] == "px").mean(), 3)
        r["CV pnsn macro F1"] = round(f1_score(P.cls, cv[P.index], average="macro"), 3)
        rnd = sm.in_random.astype(bool).to_numpy(); sb = b(sm).to_numpy()
        r["B px"] = round((pb[rnd] == "px").mean(), 3)
        for bb in ["weak", "mid", "strong"]:
            r[f"B eq {bb}"] = round((pb[rnd & (sb == bb)] == "eq").mean(), 3)
        r["B px | v3 px"] = round((pb[(sm.v3_class == "px").to_numpy()] == "px").mean(), 3)
        R.append(r); print(r, flush=True)
R = pd.DataFrame(R).set_index(["features", "weights"]).T
print(R.to_string()); open("/data/wsd01/ak287/event_net/weak_eq_v13.txt", "w").write(R.to_string() + "\n")
