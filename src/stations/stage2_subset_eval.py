"""Stage 2 (event classifier, qxn+amp+pick) fitted and tested on the 30-station features vs. the 17-station network
features (dashboard/book/figures/stations/station_table.csv, proposal core/add). Same training events (before 2021),
same held-out test A: PNSN 2021-22 events with an analyst label (event_net.fair).
  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/stations/stage2_subset_eval.py
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from event_net import event_feats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
EN = "/data/wsd01/ak287/event_net"
T = pd.read_csv(os.path.join(HERE, "..", "..", "dashboard", "book", "figures", "stations", "station_table.csv"))
SEL = set((T.Network + "." + T.Station)[T.proposal.isin(["core", "add"])])
CL = ["eq", "px", "su"]
COLS = None
for name, keep in [("30 stations", None), (f"{len(SEL)} stations", SEL)]:
    f = event_feats(EN, "v13", keep)
    cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det",
                                                    "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    tr = f[f.split == "train"]; A = f[(f.split == "test") & (f.source == "pnsn")]
    y = tr.cls.map(CL.index)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
    ya = A.cls.map(CL.index).to_numpy(); pa = clf.predict(A[cols])
    print(f"\n== {name}: train {len(tr)}, test A {len(A)} {A.cls.value_counts().to_dict()}; median n_sta in test {A.n_sta.median():.0f}")
    print("macro F1", round(f1_score(ya, pa, average="macro"), 3), "| per class recall:",
          {c: round(float((pa[ya == i] == i).mean()), 3) for i, c in enumerate(CL)})
    print(pd.crosstab(pd.Series(np.array(CL)[ya], name="analyst"), pd.Series(np.array(CL)[pa], name="model")).to_string())
