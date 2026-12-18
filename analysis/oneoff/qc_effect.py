# Effect of the station-QC drop (event_net.BAD_SPANS) on the tests: no drop / RUSH only / all QC spans
import sys, json; sys.path.insert(0, "src/retrain")
import numpy as np, pandas as pd, event_net
from event_net import event_feats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
CL = ["eq", "px", "su"]
ALL = list(event_net.BAD_SPANS)
VARIANTS = {"none": [], "rush": [("CC.RUSH", "2020-03-19", "2020-06-17")], "qc": ALL}
out = {}
for name, bad in VARIANTS.items():
    event_net.BAD_SPANS = bad
    f = event_feats("/data/wsd01/ak287/event_net", "v13"); sm = event_feats("/data/wsd01/ak287/event_net_summit", "v13")
    cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det", "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    A = f[(f.split == "test") & (f.source == "pnsn")].copy(); B = sm[sm.in_random.astype(bool)].copy()
    tr0 = f[f.split == "train"]
    res = dict(F1=[], Bpx=[])
    for seed in range(11):
        tr = tr0 if seed == 0 else tr0.sample(frac=.95, random_state=seed)
        y = tr.cls.map(CL.index)
        c = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
        pa, pb = c.predict(A[cols]), c.predict(B[cols])
        res["F1"].append(f1_score(A.cls.map(CL.index), pa, average="macro")); res["Bpx"].append(float((pb == 1).mean()))
        if seed == 0:
            A["p"] = np.array(CL)[pa]; B["p"] = np.array(CL)[pb]
            yr = {}
            for y_ in ["2021", "2022"]:
                a = A[A.tref.str[:4] == y_]; b = B[B.tref.str[:4] == y_]
                yr[y_] = dict(eq_su=float((a[a.cls == "eq"].p == "su").mean()), eq_eq=float((a[a.cls == "eq"].p == "eq").mean()),
                              n_eq=int((a.cls == "eq").sum()), px_px=float((a[a.cls == "px"].p == "px").mean()), n_px=int((a.cls == "px").sum()),
                              B_px=float((b.p == "px").mean()), B_n=len(b), top_d=float(b.top_d_summit.median()))
            cm = pd.crosstab(A.cls, A.p, normalize="index").reindex(columns=CL, fill_value=0)
            r0 = dict(F1=res["F1"][0], Bpx=res["Bpx"][0], su_px=float(cm.loc["su", "px"]), eq_su=float(cm.loc["eq", "su"]),
                      px_su=float(cm.loc["px", "su"]), Beq=float((B.p == "eq").mean()), years=yr)
    out[name] = dict(r0, F1_range=[min(res["F1"][1:]), max(res["F1"][1:])], Bpx_range=[min(res["Bpx"][1:]), max(res["Bpx"][1:])],
                     n_train_touched=int(0))
    print(name, json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out[name].items() if k != "years"}), flush=True)
    print("   ", {y_: {k: round(v, 3) if isinstance(v, float) else v for k, v in d.items()} for y_, d in yr.items()}, flush=True)
json.dump(out, open("dashboard/association/data/qc_effect.json", "w"), indent=1)
