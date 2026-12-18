import sys, os, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ak287/pnw_handoff/src")
import numpy as np, pandas as pd, sklearn
import stage2 as s2
D = "/data/wsd01/ak287/relabel_v3/days/2020-07-28"
ev = pd.read_csv(f"{D}/events.csv").rename(columns={"tref": "onset"})
q = pd.read_csv(f"{D}/qxn.csv").query("model == 'v13'").drop(columns="model")
pk = pd.read_csv(f"{D}/picks.csv")
f = s2.features(ev, q, pk)
lab = s2.label(f, s2.classifier())
ref = pd.read_csv("/data/wsd01/ak287/relabel_v3/labels.csv").query("id in @lab.id")
m = lab.merge(ref[["id", "label", "p_eq", "p_px", "p_su"]], on="id", suffixes=("", "_cat"))
d = np.abs(m[["p_eq", "p_px", "p_su"]].values - m[["p_eq_cat", "p_px_cat", "p_su_cat"]].values)
print("sklearn", sklearn.__version__, "| events", len(m), "of", len(ev), "| max |dp|", d.max().round(5), "| labels same", (m.label == m.label_cat).sum())
