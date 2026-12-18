import os, sys, time; os.environ["OMP_NUM_THREADS"] = "1"; sys.path.insert(0, "src/retrain")
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from event_net import event_feats
KEEP = set("UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR".split(","))
CL = ["eq", "px", "su"]
t = time.time(); f = event_feats("/data/wsd01/ak287/event_net", "v13", KEEP)
cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det", "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
tr = f[f.split == "train"]; y = tr.cls.map(CL.index); t1 = time.time()
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
print(f"one-time: training features {t1-t:.1f} s, fit {time.time()-t1:.1f} s ({len(tr)} events)")
D = "/data/wsd01/ak287/relabel_v3/days/2020-07-28"
for rep in range(3):
    a = time.time(); e = event_feats(D, "v13", KEEP); b = time.time(); p = clf.predict_proba(e[cols]); c = time.time()
    print(f"rep {rep}: {len(e)} events; features {b-a:.2f} s, GBM predict {c-b:.4f} s")
c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["onset_utc"]); print("catalog_v3 events that day", c.onset_utc.str.startswith("2020-07-28").sum())
