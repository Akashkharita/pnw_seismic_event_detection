"""Blind test of the source features on the NPS geologic-event database events (morageology.com, timed ones).

Train on the other Rainier references only (ESEC, flow log, REDPy icequakes, PNSN summit LF), then score the NPS
events, which the model never saw:
  rockfall vs snow avalanche   logistic regression (as source_tests.py) on the all_ok features; AUC and the class each
                               NPS rockfall / avalanche is given (threshold = the training classes' balanced point, 0)
  mass movement vs icequake    same, trained on mass movements vs icequakes; share of NPS mass movements called mass movement
  ~/miniconda3/envs/surface/bin/python src/source/source_blind.py
Out: W/source_blind.json
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
from source_tests import auc, MM                               # noqa: E402


def fit_score(tr, te, cols, pos):
    X = tr[cols].to_numpy(float); med = np.nanmedian(X, 0); X = np.where(np.isnan(X), med, X); mu, sd = X.mean(0), X.std(0) + 1e-9
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((X - mu) / sd, tr.cls.isin(pos).astype(int))
    Y = te[cols].to_numpy(float); Y = np.where(np.isnan(Y), med, Y)
    return m.decision_function((Y - mu) / sd)


def main():
    sets = json.load(open(os.path.join(P.W, "source_tests_honest.json")))["sets"]; cols = sets["all_ok"]
    Fr = pd.read_parquet(os.path.join(P.W, "ref_features.parquet")).drop(columns=["source"], errors="ignore")
    Fr = Fr.merge(pd.read_csv(os.path.join(P.W, "refs_used.csv"))[["id", "source"]], on="id")
    tr, te = Fr[Fr.source != "NPS"], Fr[Fr.source == "NPS"]
    out = {}
    a = tr[tr.cls.isin(["rockfall", "snow avalanche"])]; b = te[te.cls.isin(["rockfall", "snow avalanche"])].copy()
    b["score"] = fit_score(a, b, cols, ["rockfall"]); b["called"] = np.where(b.score > 0, "rockfall", "snow avalanche")
    out["rockfall vs snow avalanche"] = dict(n=b.cls.value_counts().to_dict(), auc=round(auc(b.score[b.cls == "rockfall"].to_numpy(), b.score[b.cls != "rockfall"].to_numpy()), 3),
                                             events=b[["id", "cls", "called", "score"]].round(2).to_dict("records"))
    a = tr[tr.cls.isin(MM + ["icequake"])]; b = te[te.cls.isin(MM)].copy()
    b["score"] = fit_score(a, b, cols, MM)
    out["mass movement vs icequake"] = dict(n=b.cls.value_counts().to_dict(), called_mm=round(float((b.score > 0).mean()), 3),
                                            by_class=b.assign(mm=b.score > 0).groupby("cls").mm.mean().round(2).to_dict())
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(P.W, "source_blind.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
