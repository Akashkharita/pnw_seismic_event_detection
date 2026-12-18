"""How well do the reference classes separate, and which source features do it? (4 Dec 2026)

Classes: rockfall, ice fall, snow avalanche, icequake (REDPy families), summit LF (PNSN eq at the summit); debris flow
left out. Features: the 'source8' clustering set (src_24_12, src_48_24, dur0_24, dur_slope_24, pk_slope_24,
pk_scatter_24, site_left_24, rise_near), quantile-normal on the su sample, NaN -> 0 (the sample median).
Held-out scheme: leave one GROUP out, group = episode (class | day) for the observed classes and the REDPy family for
icequakes (members of one family are near copies, so a family is never split between train and test).

  pairs      every pair of classes: logistic (balanced) held-out AUC, 95% bootstrap over groups
  multi      5-class multinomial logistic and a random forest: held-out balanced accuracy and confusion matrix
  features   per pair: single-feature AUC (direction-free, max(AUC, 1 - AUC)); for the 5-class logistic: permutation
             importance (drop in held-out balanced accuracy when one feature is shuffled within the test groups, 20x)
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/ref_separability.py
Out: PS_OUT/separability[_no_<SEP_DROP>]/result.json, held_out.parquet
"""
import os, sys, json, itertools
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, confusion_matrix

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import source_scoring as SS                                    # noqa: E402

CLS = ["rockfall", "ice fall", "snow avalanche", "icequake", "summit LF"]
FEATS = ["src_24_12", "src_48_24", "dur0_24", "dur_slope_24", "pk_slope_24", "pk_scatter_24", "site_left_24", "rise_near"]
NB, NPERM, SEED = 500, 20, 0
O = os.path.join(SS.W, "separability")
if os.environ.get("SEP_DROP"):              # SEP_DROP=dur_slope_24: rerun without features (dur_slope follows network geometry)
    FEATS = [f for f in FEATS if f not in os.environ["SEP_DROP"].split(",")]; O += "_no_" + os.environ["SEP_DROP"].replace(",", "_")


def data():
    S, Fr, _ = SS.data()
    Fr = Fr[Fr.cls.isin(CLS)].dropna(subset=["dur0_24", "src_24_12"]).reset_index(drop=True)
    Fr["group"] = np.where(Fr.cls == "icequake", "fam" + Fr.id.str.extract(r"redpy(\d+)_")[0].fillna(""), Fr.episode)
    T = SS.prep(FEATS, S.dropna(subset=FEATS))
    return Fr, T(Fr)


def held_out(X, y, g, make):
    """Leave-one-group-out predicted probabilities (columns = sorted classes of y)."""
    cl = np.unique(y); P = np.full((len(y), len(cl)), np.nan)
    for k in np.unique(g):
        m = g == k
        if len(np.unique(y[~m])) < len(cl):
            continue
        P[m] = make().fit(X[~m], y[~m]).predict_proba(X[m])
    return cl, P


def boot_auc(y, s, g, rng):
    ug = np.unique(g); idx = {k: np.where(g == k)[0] for k in ug}; out = []
    for _ in range(NB):
        i = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        if len(np.unique(y[i])) == 2:
            out.append(roc_auc_score(y[i], s[i]))
    return [round(float(np.percentile(out, q)), 3) for q in (2.5, 97.5)]


def main():
    os.makedirs(O, exist_ok=True)
    Fr, X = data(); y, g = Fr.cls.values, Fr.group.values; rng = np.random.default_rng(SEED)
    res = dict(n=Fr.cls.value_counts().to_dict(), groups=Fr.groupby("cls").group.nunique().to_dict(), pairs={}, single={})
    print("n", res["n"], "groups", res["groups"], flush=True)
    lr = lambda: LogisticRegression(C=SS.C_REG, class_weight="balanced", max_iter=3000)
    for a, b in itertools.combinations(CLS, 2):
        m = np.isin(y, [a, b]); yy = (y[m] == b).astype(int)
        cl, P = held_out(X[m], yy, g[m], lr); s = P[:, 1]; ok = np.isfinite(s)
        auc = roc_auc_score(yy[ok], s[ok])
        single = {}
        for j, f in enumerate(FEATS):
            u = roc_auc_score(yy, X[m][:, j]); single[f] = round(float(max(u, 1 - u)), 3)
        key = f"{a} | {b}"
        res["pairs"][key] = dict(auc=round(float(auc), 3), ci=boot_auc(yy[ok], s[ok], g[m][ok], rng))
        res["single"][key] = dict(sorted(single.items(), key=lambda kv: -kv[1]))
        top = list(res["single"][key].items())[:3]
        print(f"{key:32s} AUC {auc:.2f} {res['pairs'][key]['ci']}  top: {top}", flush=True)
    multi = {}
    for name, make in [("logistic", lambda: LogisticRegression(C=SS.C_REG, class_weight="balanced", max_iter=5000)),
                       ("forest", lambda: RandomForestClassifier(400, min_samples_leaf=3, class_weight="balanced", random_state=SEED, n_jobs=8))]:
        cl, P = held_out(X, y, g, make); ok = np.isfinite(P).all(1); pred = cl[np.argmax(P[ok], 1)]
        multi[name] = dict(bal_acc=round(float(balanced_accuracy_score(y[ok], pred)), 3), chance=round(1 / len(cl), 3),
                           confusion=pd.DataFrame(confusion_matrix(y[ok], pred, labels=CLS), index=CLS, columns=CLS).to_dict(),
                           recall={c: round(float((pred[y[ok] == c] == c).mean()), 3) for c in CLS})
        print(name, "balanced acc", multi[name]["bal_acc"], multi[name]["recall"], flush=True)
        if name == "logistic":
            Fr.loc[ok, "pred"] = pred
            for k, c in enumerate(cl):
                Fr.loc[ok, f"p_{c}"] = P[ok, k]
            base = multi[name]["bal_acc"]; imp = {}
            for j, f in enumerate(FEATS):
                d = []
                for r in range(NPERM):
                    Xp = X.copy(); Xp[:, j] = rng.permutation(Xp[:, j])
                    _, Pp = held_out(Xp, y, g, make); okp = np.isfinite(Pp).all(1)
                    d.append(base - balanced_accuracy_score(y[okp], cl[np.argmax(Pp[okp], 1)]))
                imp[f] = [round(float(np.mean(d)), 3), round(float(np.std(d)), 3)]
                print("perm", f, imp[f], flush=True)
            multi[name]["perm_importance"] = dict(sorted(imp.items(), key=lambda kv: -kv[1][0]))
    res["multi"] = multi
    Fr.drop(columns=[c for c in Fr.columns if c.startswith("L_")]).to_parquet(os.path.join(O, "held_out.parquet"), index=False)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1)
    print("SEP_DONE", flush=True)


if __name__ == "__main__":
    main()
