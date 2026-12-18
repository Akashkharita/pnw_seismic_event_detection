"""Infrasound as labels: can the seismic source features tell an su that was heard in the air from one that, with good
infrasound coverage, was not? The heard class is "acoustic su": on the C79 references the rule fires on rockfall and ice
fall, never on snow avalanches (0/13) or debris flows (0/14), rarely on icequakes (1/195 at >= 4 arrays) and on some
summit LF (5/85) - so it is surface impacts, not avalanches, and not a pure rockfall label.

Events: the infrasound scan (infra_scan, since Jul 2020, <= 10 km, M >= 0) that are also in the clustering sample
(source_features, path/site-corrected features).
  heard    n_coh >= POS_N arrays with the coherent arrival
  silent   n_coh == 0 and sensitivity (infra_geometry: P(fire | acoustic source)) >= NEG_S
Feature sets, each scored with CV grouped by calendar month (K folds, HistGradientBoosting; 14-day chains merge
nearly all of these events into one episode):
  base     M, distance from summit, surface elevation, snr3, n_sta, sensitivity: what detection itself depends on
  seis     the all_ok source features (shape, spectrum, site-corrected)
  both     base + seis; the gain over base is what the seismic shape adds
Also: univariate AUC of every feature and of fall_score (trained on the references only, never on these labels);
the seis score's AUC within M x sensitivity strata (not a magnitude or coverage proxy); month-block bootstrap 95% CI.
  ~/miniconda3/envs/surface/bin/python src/subtype/infra_labels.py
Out: /data/wsd01/ak287/subtype/infra_scan/labels/ (labels.parquet, test.json)
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "source"))
import infra_scan as IS                                        # noqa: E402
from source_tests import auc                                   # noqa: E402

W = "/data/wsd01/ak287/source/epoch"
O = os.path.join(IS.D, "labels")
POS_N, NEG_S, K, NB, SEED = 4, 0.5, 5, 300, 0
BASE = ["M", "d_summit_km", "surf_elev_km", "snr3", "n_sta", "sens"]


def data():
    E = pd.read_parquet(os.path.join(IS.D, "geometry", "events.parquet"))
    S = pd.read_parquet(os.path.join(W, "source_features.parquet"))
    seis = json.load(open(os.path.join(W, "source_tests_honest.json")))["sets"]["all_ok"]
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "fall_score", "src_cluster", "tmpl_fall"])
    X = E.merge(S[["id", "snr3", "n_sta"] + seis], on="id").merge(C, on="id", how="left")
    X["y"] = np.where(X.n_coh >= POS_N, 1, np.where((X.n_coh == 0) & (X.sens >= NEG_S), 0, -1))
    X = X[X.y >= 0].reset_index(drop=True)
    X["episode"] = pd.to_datetime(X.t_onset, utc=True, format="ISO8601").dt.strftime("%Y-%m")       # month blocks
    return X, seis


def cv_score(X, cols, seed=SEED):
    p = np.full(len(X), np.nan)
    for tr, te in GroupKFold(K).split(X, X.y, X.episode):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=seed)
        m.fit(X.loc[tr, cols], X.y[tr]); p[te] = m.predict_proba(X.loc[te, cols])[:, 1]
    return p


def boot_auc(X, scores, rng):
    """AUC per score and episode-bootstrap CI, plus CI of differences against 'base'."""
    ep = X.episode.to_numpy(); u = np.unique(ep); idx = [np.where(ep == e)[0] for e in u]
    y = X.y.to_numpy(); out = {}
    obs = {k: auc(s[y == 1], s[y == 0]) for k, s in scores.items()}
    B = {k: [] for k in scores}
    for _ in range(NB):
        b = np.concatenate([idx[i] for i in rng.integers(len(u), size=len(u))]); yb = y[b]
        for k, s in scores.items():
            B[k].append(auc(s[b][yb == 1], s[b][yb == 0]))
    for k in scores:
        out[k] = dict(auc=round(obs[k], 3), ci=np.round(np.percentile(B[k], [2.5, 97.5]), 3).tolist())
        if k != "base" and "base" in scores:
            d = np.array(B[k]) - np.array(B["base"])
            out[k]["gain_over_base"] = round(obs[k] - obs["base"], 3); out[k]["gain_ci"] = np.round(np.percentile(d, [2.5, 97.5]), 3).tolist()
    return out


def strat_auc(X, s):
    """AUC within M-bin x sensitivity-tercile strata, pooled with weights = pairs."""
    st = pd.cut(X.M, [-1, 0.5, 1.0, 9], labels=False).astype(str) + "_" + pd.qcut(X.sens, 3, labels=False).astype(str)
    num = den = 0.0
    for g in st.unique():
        m = (st == g).to_numpy(); a, b = s[m & (X.y == 1).to_numpy()], s[m & (X.y == 0).to_numpy()]
        if len(a) >= 5 and len(b) >= 5:
            w = len(a) * len(b); num += auc(a, b) * w; den += w
    return round(num / den, 3) if den else np.nan


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    X, seis = data()
    print(len(X), "events: heard", int(X.y.sum()), "silent", int((X.y == 0).sum()), "episodes", X.episode.nunique(), flush=True)
    sc = {"base": cv_score(X, BASE), "seis": cv_score(X, seis), "both": cv_score(X, BASE + seis)}
    fs = X.fall_score.to_numpy()
    res = boot_auc(X, {**sc, "fall_score": np.nan_to_num(fs, nan=np.nanmedian(fs))}, rng)
    res["seis"]["auc_within_M_x_sens"] = strat_auc(X, sc["seis"])
    res["fall_score"]["auc_within_M_x_sens"] = strat_auc(X, np.nan_to_num(fs, nan=np.nanmedian(fs)))
    uni = {}
    for f in seis + BASE:
        v = X[f].to_numpy(float); ok = np.isfinite(v)
        uni[f] = dict(auc=round(auc(v[ok & (X.y == 1)], v[ok & (X.y == 0)]), 3),
                      heard=round(float(np.nanmedian(v[X.y == 1])), 3), silent=round(float(np.nanmedian(v[X.y == 0])), 3))
    clus = {int(c): dict(n=int((X.src_cluster == c).sum()), heard_share=round(float(X.y[X.src_cluster == c].mean()), 3)) for c in sorted(X.src_cluster.dropna().unique())}
    out = dict(n=len(X), heard=int(X.y.sum()), silent=int((X.y == 0).sum()), episodes=int(X.episode.nunique()),
               scores=res, univariate=uni, cluster=clus,
               tmpl_fall=dict(heard=round(float(X.tmpl_fall[X.y == 1].mean()), 3), silent=round(float(X.tmpl_fall[X.y == 0].mean()), 3)))
    X.assign(**{f"cv_{k}": np.round(v, 4) for k, v in sc.items()}).to_parquet(os.path.join(O, "labels.parquet"), index=False)
    json.dump(out, open(os.path.join(O, "test.json"), "w"), indent=1, default=float)
    print(json.dumps({k: out[k] for k in ["scores", "cluster", "tmpl_fall"]}, indent=1))
    print("univariate", json.dumps(uni))
    print("ALL_DONE")


if __name__ == "__main__":
    main()
