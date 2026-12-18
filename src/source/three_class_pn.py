"""Quake / fall / avalanche with the onset (PhaseNet, 3-component) features added (7 Dec 2026).

Held-out (four_class episodes) multinomial logistic on: A rise + duration (corrected); B = A + P probability, S
probability and S - P time (pn3c, instance and stead weights); C = B + wide-window infrasound share; D = onset only.
Season-only baseline and a winter-only check for fall vs avalanche. Pre-registered target (as four_class): every class
recall >= 0.80 and fall / avalanche recall >= season baseline + 0.15 -> CLEAR.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/three_class_pn.py
Out: W/audit/impulse/three_class_pn.json
"""
import json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import confusion_matrix
import four_class as FC
warnings.filterwarnings("ignore")
C3 = ["quake", "fall", "avalanche"]
ONSET = ["p_max_instance", "p_max_stead", "s_max_instance", "sp_s_instance"]


def heldout(D, cols):
    y = D.c3.values; g = D.ep.values; pred = np.array([None] * len(D), dtype=object); prob = np.full((len(D), 3), np.nan)
    for e in np.unique(g):
        m = g == e
        if set(y[~m]) != set(C3):
            continue
        X = D.loc[~m, cols].fillna(D.loc[~m, cols].median()); Xt = D.loc[m, cols].fillna(D.loc[~m, cols].median())
        mod = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)).fit(X.values, y[~m])
        pr = mod.predict_proba(Xt.values)[:, [list(mod.classes_).index(c) for c in C3]]; prob[m] = pr; pred[m] = np.array(C3)[pr.argmax(1)]
    ok = pred != None; cm = confusion_matrix(y[ok], pred[ok].astype(str), labels=C3); conf = np.nanmax(prob[ok], 1) >= 0.8
    return dict(confusion=pd.DataFrame(cm, index=C3, columns=C3).to_dict(orient="index"), recall={c: round(float(cm[i, i] / cm[i].sum()), 3) for i, c in enumerate(C3)},
                precision={c: round(float(cm[i, i] / cm[:, i].sum()), 3) if cm[:, i].sum() else None for i, c in enumerate(C3)},
                confident_share=round(float(conf.mean()), 3), confident_acc=round(float((pred[ok][conf] == y[ok][conf]).mean()), 3) if conf.any() else None,
                n=int(ok.sum()))


def main():
    R = FC.load(); P = pd.read_parquet(f"{FC.W}/audit/impulse/pn3c_events.parquet")[["id"] + ONSET]
    D = R.merge(P, on="id", how="inner").reset_index(drop=True); D["c3"] = D.cls.replace({"icequake": "quake", "summit LF": "quake"})
    A = ["dur_e_bb_r", "rise_bb_r"]; res = dict(n=D.c3.value_counts().to_dict())
    sets = {"A rise+dur": (D, A), "B +onset": (D, A + ONSET), "D onset only": (D, ONSET), "season only": (D, ["winter"])}
    Di = D.dropna(subset=["frac"]).reset_index(drop=True); sets.update({"B on infra subset": (Di, A + ONSET), "C +onset+infra": (Di, A + ONSET + FC.INF), "season only (infra subset)": (Di, ["winter"])})
    for nm, (d, cols) in sets.items():
        res[nm] = heldout(d, cols); print(nm, json.dumps(res[nm]["recall"]), "prec", json.dumps(res[nm]["precision"]), "conf", res[nm]["confident_share"], res[nm]["confident_acc"], flush=True)
    for nm, base in (("B +onset", "season only"), ("C +onset+infra", "season only (infra subset)")):
        r, b = res[nm]["recall"], res[base]["recall"]
        res[nm]["verdict"] = "CLEAR" if all(r[c] >= 0.8 for c in C3) and r["fall"] - b["fall"] >= 0.15 and r["avalanche"] - b["avalanche"] >= 0.15 else "NOT CLEAR"
        print(nm, res[nm]["verdict"], flush=True)
    Wd = D[(D.winter == 1) & D.c3.isin(["fall", "avalanche"])]
    res["winter_falls_vs_aval_pmax"] = Wd.groupby("c3")[ONSET[:2]].apply(lambda x: x.round(3).values.tolist()).to_dict()
    print("winter values", json.dumps(res["winter_falls_vs_aval_pmax"]), flush=True)
    json.dump(res, open(f"{FC.W}/audit/impulse/three_class_pn.json", "w"), indent=1)


if __name__ == "__main__":
    main()
