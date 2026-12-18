"""Two-step naming of su: quake (icequake + summit LF) vs mass movement, then fall vs avalanche (7 Dec 2026).

Step 1  binary logistic (class-balanced, standardised), held out by episode (four_class.load episodes); precision-recall
        curve for 'mass movement'; thresholds reaching precision 0.8 and 0.9 on the references, the recall kept there,
        and the precision those thresholds would give at other mass-movement prevalences (5, 10, 20, 30%), from the
        held-out true and false positive rates
Step 2  fall vs avalanche among the mass-movement references (held out by episode), on all of them and on those passing
        the step-1 threshold; season-only baseline alongside
Also    a dedicated 3-class model (quake / fall / avalanche) for comparison with the merged 4-class result
Feature sets: seismic (7 features, all references), seismic + infrasound (references with infrasound), rise time only.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/two_stage.py
Out: W/audit/two_stage/{result.json, pr_curve.png}
"""
import os, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, precision_recall_curve, confusion_matrix
import four_class as FC
warnings.filterwarnings("ignore")
O = f"{FC.W}/audit/two_stage"


def heldout(D, cols, y):
    s = np.full(len(D), np.nan); g = D.ep.values
    for e in np.unique(g):
        m = g == e
        if len(set(y[~m])) < 2:
            continue
        X = D.loc[~m, cols].fillna(D.loc[~m, cols].median()).values; Xt = D.loc[m, cols].fillna(D.loc[~m, cols].median()).values
        s[m] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)).fit(X, y[~m]).predict_proba(Xt)[:, 1]
    return s


def step1(D, cols, tag):
    y = D.cls.isin(["fall", "avalanche"]).astype(int).values; s = heldout(D, cols, y); ok = np.isfinite(s); y, s = y[ok], s[ok]
    p, r, t = precision_recall_curve(y, s); out = dict(n_mm=int(y.sum()), n_quake=int((1 - y).sum()), auc=round(float(roc_auc_score(y, s)), 3), prevalence=round(float(y.mean()), 3))
    for target in (0.8, 0.9):
        idx = np.where(p[:-1] >= target)[0]
        if len(idx) == 0:
            out[f"prec{target}"] = None; continue
        i = idx[np.argmax(r[idx])]; thr = t[i]; tp = ((s >= thr) & (y == 1)).sum(); fp = ((s >= thr) & (y == 0)).sum()
        tpr, fpr = tp / y.sum(), fp / (1 - y).sum()
        out[f"prec{target}"] = dict(threshold=round(float(thr), 3), recall=round(float(tpr), 3), fpr=round(float(fpr), 4), n_called=int(tp + fp),
                                    precision_at_prevalence={str(pi): round(float(pi * tpr / (pi * tpr + (1 - pi) * fpr)), 3) if (tpr + fpr) > 0 else None
                                                             for pi in (0.05, 0.1, 0.2, 0.3)})
    thr5 = 0.5; tpr5 = ((s >= thr5) & (y == 1)).sum() / y.sum(); fpr5 = ((s >= thr5) & (y == 0)).sum() / (1 - y).sum()
    out["at_0.5"] = dict(recall=round(float(tpr5), 3), fpr=round(float(fpr5), 3), precision_refs=round(float(((s >= thr5) & (y == 1)).sum() / max((s >= thr5).sum(), 1)), 3))
    print(tag, "step1", json.dumps(out), flush=True)
    return out, (p, r), pd.Series(s, index=D.index[ok])


def step2(D, cols, keep_ids, tag):
    M = D[D.cls.isin(["fall", "avalanche"])].copy(); y = (M.cls == "avalanche").astype(int).values
    s = heldout(M, cols, y); w = heldout(M, ["winter"], y); out = {}
    for nm, sel in (("all_mm_refs", np.ones(len(M), bool)), ("passing_step1", M.id.isin(keep_ids).values)):
        ok = sel & np.isfinite(s)
        if ok.sum() < 4 or len(set(y[ok])) < 2:
            out[nm] = dict(n=int(ok.sum())); continue
        pred = (s[ok] >= 0.5).astype(int); cm = confusion_matrix(y[ok], pred, labels=[0, 1])
        out[nm] = dict(n_fall=int((y[ok] == 0).sum()), n_aval=int((y[ok] == 1).sum()), auc=round(float(roc_auc_score(y[ok], s[ok])), 3),
                       recall_fall=round(float(cm[0, 0] / cm[0].sum()), 3), recall_aval=round(float(cm[1, 1] / cm[1].sum()), 3),
                       season_only_auc=round(float(roc_auc_score(y[ok], w[ok])), 3) if np.isfinite(w[ok]).all() else None)
    print(tag, "step2", json.dumps(out), flush=True)
    return out


def three_class(D, cols, tag):
    D = D.copy(); D["c3"] = D.cls.replace({"icequake": "quake", "summit LF": "quake"}); C3 = ["quake", "fall", "avalanche"]
    g = D.ep.values; y = D.c3.values; pred = np.array([None] * len(D), dtype=object)
    for e in np.unique(g):
        m = g == e
        if set(y[~m]) != set(C3):
            continue
        X = D.loc[~m, cols].fillna(D.loc[~m, cols].median()).values; Xt = D.loc[m, cols].fillna(D.loc[~m, cols].median()).values
        pred[m] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000)).fit(X, y[~m]).predict(Xt)
    ok = pred != None; cm = confusion_matrix(y[ok], pred[ok].astype(str), labels=C3)
    out = dict(confusion=pd.DataFrame(cm, index=C3, columns=C3).to_dict(orient="index"),
               recall={c: round(float(cm[i, i] / cm[i].sum()), 3) for i, c in enumerate(C3)},
               precision={c: round(float(cm[i, i] / cm[:, i].sum()), 3) if cm[:, i].sum() else None for i, c in enumerate(C3)})
    print(tag, "3class", json.dumps(out), flush=True)
    return out


def main():
    os.makedirs(O, exist_ok=True)
    R = FC.load(); Ri = R.dropna(subset=["frac"]).reset_index(drop=True)
    sets = {"seismic": (R, FC.FE), "seismic+infra": (Ri, FC.FE + FC.INF), "seismic_infra_subset": (Ri, FC.FE), "rise_only": (R, ["rise_bb_r"])}
    res = {}; curves = {}
    for nm, (D, cols) in sets.items():
        s1, curves[nm], sc = step1(D, cols, nm)
        r = dict(step1=s1)
        if s1.get("prec0.8"):
            keep = D.loc[sc.index[sc >= s1["prec0.8"]["threshold"]], "id"]
            r["step2"] = step2(D, cols if nm != "rise_only" else FC.FE, set(keep), nm)
        r["three_class"] = three_class(D, cols, nm); res[nm] = r
    json.dump(res, open(f"{O}/result.json", "w"), indent=1)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    f, ax = plt.subplots(figsize=(7, 5), dpi=150)
    for nm, (p, r) in curves.items():
        ax.plot(r, p, lw=2, label=f"{nm} (AUC {res[nm]['step1']['auc']})")
    for t in (0.8, 0.9):
        ax.axhline(t, color="#898781", ls="--", lw=1)
    ax.set_xlabel("recall of mass movements (share of the 39 / 24 references kept)"); ax.set_ylabel("precision of 'mass movement' calls (reference mix)")
    ax.set_title("Step 1: quake vs mass movement, held out by episode", loc="left", fontsize=11); ax.legend(frameon=False, fontsize=9); ax.grid(color="#e1e0d9")
    ax.set_xlim(0, 1.02); ax.set_ylim(0, 1.02); f.tight_layout(); f.savefig(f"{O}/pr_curve.png"); print("TWO_DONE", flush=True)


if __name__ == "__main__":
    main()
