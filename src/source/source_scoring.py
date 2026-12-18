"""Supervised source scores with per-event uncertainty for the clustering sample su (2 Dec 2026). Clustering found one
continuum (top_tier_clusters, ref_matched_clusters, full_network_features); the reference classes still separate, so
score each event against them and say how sure the score is.

  stage A  mass movement (rockfall, ice fall, snow avalanche, debris flow) vs quake-like (REDPy icequakes, PNSN summit LF)
           features FEAT_A (the path-independent source features of 30 Nov, no dur_slope_24: its rock/avalanche signal was
           station geometry, full_network_features)
  stage B  snow avalanche vs rockfall; ice fall (in between, adding it to the rock class drops the AUC 0.69 -> 0.62) and
           debris flow (few, far, other process) left out and placed as checks; features FEAT_B (source duration, peak-time scatter, spectral slopes, rise time near)
  model    logistic (C = C_REG, balanced classes: probabilities are for EQUAL priors, not catalog shares) on quantile-normal
           features (fit on the sample; NaN -> median)
Uncertainty per event (NB draws)
  model        bootstrap of reference episodes (one day = one episode), resampled within class, refit
  measurement  the same model applied to the features from the odd and the even ranked stations (validity/subset_*):
               sd of the full-station logit = 1.4826 MAD(odd - even) / 2, pooled in bins of feature stations x snr3
               tercile; one normal draw per bootstrap model
  interval     5-95% of the resulting probabilities; tier: 'A-like' if the 5% bound > 0.5, 'B-like' if the 95% bound
               < 0.5, else 'uncertain'. Stage B tier only for events that are mass-movement-like or uncertain in A.
  domain       in_ref_range: M and snr3 within the 5-95% range of the mass-movement references
Checks (none of these enter the model)
  refs     leave-one-episode-out AUC, Brier and a 3-bin reliability table per stage; held-out debris flows in stage B
  infra    infrasound fire share among sensitive events (sens >= 0.5, 2020+) per tier: falls are heard, snow avalanches
           not (0/13, C79), so B 'fall-like' > 'avalanche-like', and A mass-movement-like > quake-like
  redpy    REDPy repeater share per A tier (quake-like should be enriched)
  season   B tier shares per calendar month
  PS_OUT=/data/wsd01/ak287/source/epoch OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/source/source_scoring.py
Out: /data/wsd01/ak287/source/epoch/scoring/ (scores.parquet, result.json)
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402

W = P.W
O = os.path.join(W, "scoring")
IS = "/data/wsd01/ak287/subtype/infra_scan"
MM = ["rockfall", "ice fall", "snow avalanche", "debris flow"]
QL = ["icequake", "summit LF"]
FEAT_A = ["dur0_24", "pk_scatter_24", "src_24_12", "src_48_24", "rise_near", "pk_slope_24", "site_left_24"]
FEAT_B = ["dur0_24", "pk_scatter_24", "src_24_12", "src_48_24", "rise_near"]
STAGES = dict(A=dict(feats=FEAT_A, pos=MM, neg=QL, names=("mass-movement-like", "quake-like")),
              B=dict(feats=FEAT_B, pos=["snow avalanche"], neg=["rockfall"], names=("avalanche-like", "rockfall-like")))
C_REG, NB, SEED = 0.3, 300, 0


def data():
    S = pd.read_parquet(os.path.join(W, "source_features.parquet"))
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "M", "d_summit_km", "surf_elev_km", "t"])
    E = pd.read_parquet(os.path.join(IS, "direct", "events.parquet"), columns=["id", "fire", "sens"])
    R = pd.read_parquet(os.path.join(IS, "redpy", "matches.parquet"), columns=["id", "match"])
    S = S.merge(C, on="id", how="left").merge(E, on="id", how="left").merge(R, on="id", how="left")
    S["match"] = S.match.astype(float)
    S["month"] = pd.to_datetime(S.t, utc=True).dt.month
    Fr = pd.read_parquet(os.path.join(W, "ref_features.parquet"))
    U = pd.read_csv(os.path.join(W, "refs_used.csv"), usecols=["id", "t0"])
    Fr = Fr.merge(U, on="id", how="left")
    Fr["episode"] = Fr.cls + "|" + pd.to_datetime(Fr.t0, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    H = {h: pd.read_parquet(os.path.join(P.W, "validity", f"subset_{h}.parquet")).set_index("id") for h in ["odd", "even"]}
    return S, Fr, H


def prep(feats, S):
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED).fit(S[feats])
    return lambda D: np.nan_to_num(qt.transform(D[feats]))


def fit(X, y):
    return LogisticRegression(C=C_REG, class_weight="balanced", max_iter=3000).fit(X, y)


def stage(name, cfg, S, Fr, H, rng, res):
    tf = prep(cfg["feats"], S)
    R = Fr[Fr.cls.isin(cfg["pos"] + cfg["neg"])].reset_index(drop=True)
    y = R.cls.isin(cfg["pos"]).to_numpy().astype(int); Xr = tf(R)
    # leave-one-episode-out
    p = np.zeros(len(R))
    for e in R.episode.unique():
        te = (R.episode == e).to_numpy(); p[te] = fit(Xr[~te], y[~te]).predict_proba(Xr[te])[:, 1]
    w = np.where(y == 1, 0.5 / y.mean(), 0.5 / (1 - y.mean()))          # equal priors, as the balanced model
    rel = pd.DataFrame(dict(p=p, y=y, w=w)).groupby(pd.cut(p, [0, 0.3, 0.7, 1.0], include_lowest=True), observed=True).apply(
        lambda g: pd.Series(dict(n=len(g), p_mean=g.p.mean(), obs_equal_prior=np.average(g.y, weights=g.w)))).round(3)
    r = dict(n_pos=int(y.sum()), n_neg=int((1 - y).sum()), loeo_auc=round(float(roc_auc_score(y, p)), 3),
             brier=round(float(np.mean((p - y) ** 2)), 3), reliability={str(k): v for k, v in rel.to_dict("index").items()},
             loeo_by_class=R.assign(p=p).groupby("cls").p.median().round(3).to_dict())
    m0 = fit(Xr, y); r["coef"] = dict(zip(cfg["feats"], np.round(m0.coef_[0], 2).tolist()))
    # held-out reference classes
    Ro = Fr[~Fr.cls.isin(cfg["pos"] + cfg["neg"])]
    if len(Ro):
        r["held_out_refs"] = Ro.assign(p=m0.predict_proba(tf(Ro))[:, 1]).groupby("cls").p.agg(["size", "median"]).round(3).to_dict("index")
    # measurement noise from station halves
    ids = H["odd"].index.intersection(H["even"].index)
    d = m0.decision_function(tf(H["odd"].loc[ids].reset_index())) - m0.decision_function(tf(H["even"].loc[ids].reset_index()))
    B = S.set_index("id").loc[ids, ["n_sta", "snr3"]].reset_index()
    B["bin"] = B.n_sta.clip(4, 8).astype(str) + "|" + pd.qcut(B.snr3, 3, labels=["lo", "mid", "hi"]).astype(str)
    sd_bin = pd.Series(d).groupby(B.bin.to_numpy()).apply(lambda v: 1.4826 * np.median(np.abs(v - np.median(v))) / 2)
    S["bin"] = S.n_sta.clip(4, 8).astype(str) + "|" + pd.cut(S.snr3, [-np.inf] + list(np.quantile(B.snr3, [1 / 3, 2 / 3])) + [np.inf], labels=["lo", "mid", "hi"]).astype(str)
    sd = S.bin.map(sd_bin).fillna(sd_bin.max()).to_numpy()
    r["meas_sd_logit"] = sd_bin.round(2).to_dict()
    # bootstrap of reference episodes x measurement draws
    Xs = tf(S); L = np.empty((NB, len(S)), np.float32); Lm = np.empty_like(L)
    eps = {c: R.episode[y == c].unique() for c in (0, 1)}
    for b in range(NB):
        pick = np.concatenate([rng.choice(eps[c], len(eps[c])) for c in (0, 1)])
        idx = np.concatenate([np.where(R.episode.to_numpy() == e)[0] for e in pick])
        Lm[b] = fit(Xr[idx], y[idx]).decision_function(Xs); L[b] = Lm[b] + rng.normal(0, sd)
    P_ = 1 / (1 + np.exp(-L))
    lo, mid, hi = np.percentile(P_, [5, 50, 95], axis=0)
    hi_name, lo_name = cfg["names"]
    S[f"p_{name}"], S[f"p_{name}_lo"], S[f"p_{name}_hi"] = mid.round(3), lo.round(3), hi.round(3)
    S[f"tier_{name}"] = np.where(lo > 0.5, hi_name, np.where(hi < 0.5, lo_name, "uncertain"))
    # share of the interval width from the model vs the measurement
    wm = np.percentile(1 / (1 + np.exp(-Lm)), [5, 95], axis=0)
    r["median_width"] = dict(total=round(float(np.median(hi - lo)), 3), model_only=round(float(np.median(wm[1] - wm[0])), 3))
    res[name] = r
    print(name, {k: v for k, v in r.items() if k not in ("reliability",)}, "\n  reliability", r["reliability"], flush=True)


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    S, Fr, H = data(); res = dict(n=len(S))
    for name, cfg in STAGES.items():
        stage(name, cfg, S, Fr, H, rng, res)
    S.loc[S.tier_A == "quake-like", "tier_B"] = "n/a (quake-like)"
    C = pd.read_csv(os.path.join(W, "ref_matched", "refs.csv"), usecols=["id", "M", "snr3"])   # MM refs with catalog M
    q = C[["M", "snr3"]].quantile([0.05, 0.95])
    S["in_ref_range"] = S.M.between(q.M.iloc[0], q.M.iloc[1]) & S.snr3.between(q.snr3.iloc[0], q.snr3.iloc[1])
    res["ref_range"] = q.round(2).to_dict()
    # checks
    sens = S[(S.sens >= 0.5) & S.fire.notna()]
    for t in ["tier_A", "tier_B"]:
        g = S.groupby(t)
        res[f"{t}_summary"] = pd.DataFrame(dict(n=g.size(), share=(g.size() / len(S)).round(3),
                                                in_ref_range=g.in_ref_range.mean().round(3),
                                                fire_sens=sens.groupby(t).fire.mean().round(3), n_sens=sens.groupby(t).size(),
                                                redpy=g.match.mean().round(3), M_med=g.M.median().round(2),
                                                dur0_med=g.dur0_24.median().round(1))).to_dict("index")
        print(t, json.dumps(res[f"{t}_summary"], default=str), flush=True)
    for sub, D in [("all", S), ("in_ref_range", S[S.in_ref_range])]:
        res[f"tier_B_by_month_{sub}"] = pd.crosstab(D.month, D.tier_B, normalize="index").round(3).to_dict("index")
    print("B by month (in ref range)", json.dumps(res["tier_B_by_month_in_ref_range"]), flush=True)
    keep = ["id", "t", "M", "snr3", "n_sta", "d_summit_km", "in_ref_range"] + [c for c in S.columns if c.startswith(("p_A", "p_B", "tier_"))]
    S[keep].to_parquet(os.path.join(O, "scores.parquet"), index=False)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
