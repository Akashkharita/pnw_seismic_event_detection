import sys, time, warnings; warnings.filterwarnings("ignore")
sys.path.insert(0, "/home/ak287/pnw_handoff/src")
import numpy as np, pandas as pd, torch
import stage2 as s2
D = "/data/wsd01/ak287/relabel_v3/days/2020-07-28"
ev = pd.read_csv(f"{D}/events.csv").rename(columns={"tref": "onset"})[["id", "onset"]]
t = time.time()
lab, f, q, pk = s2.run(ev)
print(f"run {time.time() - t:.0f} s on {'cuda' if torch.cuda.is_available() else 'cpu'}; qxn rows {len(q)}, pick rows {len(pk)}")
ref = pd.read_csv("/data/wsd01/ak287/relabel_v3/labels.csv").query("id in @ev.id")
m = lab.merge(ref[["id", "label", "p_eq", "p_px", "p_su"]], on="id", suffixes=("", "_cat"))
d = np.abs(m[["p_eq", "p_px", "p_su"]].values - m[["p_eq_cat", "p_px_cat", "p_su_cat"]].values).max(1)
print(f"events {len(m)} of {len(ev)} | labels same {(m.label == m.label_cat).sum()} | max |dp| {d.max():.4f} | within 0.01: {(d <= 0.01).sum()} | median {np.median(d):.5f}")
print(m.assign(dp=d).sort_values("dp", ascending=False).head(8)[["id", "label", "label_cat", "p_eq", "p_eq_cat", "p_px", "p_px_cat", "p_su", "p_su_cat", "dp"]].to_string(index=False))
# where do the differences come from: compare the inputs
q0 = pd.read_csv(f"{D}/qxn.csv").query("model == 'v13'"); p0 = pd.read_csv(f"{D}/picks.csv")
a = q.merge(q0, on=["id", "station"], suffixes=("", "_c"))
q.to_csv("s2B_q.csv", index=False); pk.to_csv("s2B_pk.csv", index=False)
f.to_csv("s2B_feats.csv", index=False)
