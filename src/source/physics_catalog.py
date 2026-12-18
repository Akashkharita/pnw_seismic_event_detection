"""PhD physics lab, E5 (5 Dec 2026): what are the su? Physics features on the 34k clustering sample.

Inputs: env_store_sample (velocity band envelopes on the 8-station cluster_v3 windows), the point-source fits of
physics_lab.py (station terms, distance and SNR slopes; refit here), the reference event table (physics_lab events.parquet).
Steps (one run):
  measure   physics_lab.measure_one on every sample su -> per-station features; approach (approach_test.one) per station
  reduce    feature - station term - b_d d - b_s (snr - 30), point-source fits; event value = median over stations with
            SNR >= 15 (>= 3 stations); motion = within-event OLS slope of evo_816_24 on approach_km (>= 5 stations)
  models    trained on the references, applied to the su (logistic, balanced, standardised, NaN -> median):
              Q  mass movement (rock, ice fall, avalanche, debris) vs quake-like (icequake, summit LF)
              F  flow (avalanche) vs fall (rock + ice fall), among mass movements
              I  summit LF vs icequake, among quake-like
            held-out reference AUC by leave-one-group-out for each, then fit on all references
  checks    shares with p > 0.8 / < 0.2; month and elevation pattern of each class; infrasound 'heard' (peak rule) on
            2020+ su vs predicted falls; agreement with the stage-A tier; repeatability of p_Q / p_F from odd vs even
            stations; cluster_validity.metrics on the reduced features (are there discrete groups now?)
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/physics_catalog.py
Out: W/physics_catalog/{stations.parquet, events.parquet, result.json}
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
import physics_lab as PL                                       # noqa: E402
import approach_test as AT                                     # noqa: E402
W = P.W; O = os.path.join(W, "physics_catalog"); ESS = os.path.join(W, "env_store_sample")
FEATS = ["dur_q_24", "dur_e_bb", "rise_bb", "hf_48_24", "hf_816_24", "lf_12_24", "evo_816_24"]
MODELS = {"Q": (["rockfall", "ice fall", "snow avalanche", "debris flow"], ["icequake", "summit LF"]),
          "F": (["snow avalanche"], ["rockfall", "ice fall"]),
          "I": (["summit LF"], ["icequake"])}


def _init():
    PL.ES = ESS; AT.ES = ESS


def _measure(eid):
    return PL.measure_one(eid)


def _approach(r):
    return AT.one(r)


def point_fits():
    import statsmodels.formula.api as smf
    S = pd.read_parquet(os.path.join(PL.O, "stations.parquet")); S = S[(S.snr_db >= 10) & (S.kind == "point")]
    fits = {}
    for f in FEATS:
        d = S.dropna(subset=[f]); n = d.groupby("key").id.nunique(); d = d[d.key.isin(n[n >= 8].index)]
        m = smf.ols(f"{f} ~ C(id) + C(key, Sum) + d_km + snr_db", d).fit()
        keys = sorted(d.key.unique()); st = {k: float(m.params.get(f"C(key, Sum)[S.{k}]", 0.0)) for k in keys[:-1]}; st[keys[-1]] = -sum(st.values())
        fits[f] = (st, float(m.params["d_km"]), float(m.params["snr_db"]))
    return fits


def reduce(S, fits):
    for f, (st, bd, bs) in fits.items():
        S[f + "_r"] = S[f] - S.key.map(st).fillna(0.0) - bd * S.d_km - bs * (S.snr_db - 30)
    return S


def event_table(S):
    import statsmodels.api as sm
    G = S[S.snr_db >= 15]
    V = G.groupby("id")[[f + "_r" for f in FEATS] + ["snr_db"]].median()
    V["n_sta"] = G.groupby("id").size()
    V = V[V.n_sta >= 3]
    mot = {}
    for eid, e in G.dropna(subset=["evo_816_24", "approach_km"]).groupby("id"):
        if len(e) >= 5 and e.approach_km.std() > 0.2:
            X = sm.add_constant(e[["approach_km", "d_km"]].values); mot[eid] = float(sm.OLS(e.evo_816_24.values, X).fit().params[1])
    V["motion"] = pd.Series(mot)
    return V.reset_index()


def ref_models():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import roc_auc_score
    R = pd.read_parquet(os.path.join(PL.O, "events.parquet"))
    T = pd.read_csv(os.path.join(W, "env_store", "events.csv"), usecols=["id", "t0"]); R = R.merge(T, on="id", how="left")
    R["grp"] = np.where(R.group == "icequake", "fam" + R.id.str.extract(r"redpy(\d+)_")[0].fillna(""),
                        R.group + "|" + pd.to_datetime(R.t0, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d"))
    cols = [f + "_r" for f in FEATS]; out = {}
    mk = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))
    for name, (pos, neg) in MODELS.items():
        D = R[R.group.isin(pos + neg)].reset_index(drop=True); y = D.group.isin(pos).astype(int).values; g = D.grp.values
        s = np.full(len(D), np.nan)
        for k in np.unique(g):
            m = g == k
            if len(np.unique(y[~m])) == 2:
                s[m] = mk().fit(D.loc[~m, cols].values, y[~m]).predict_proba(D.loc[m, cols].values)[:, 1]
        ok = np.isfinite(s)
        out[name] = dict(model=mk().fit(D[cols].values, y), auc=round(float(roc_auc_score(y[ok], s[ok])), 3), n_pos=int(y.sum()), n_neg=int((1 - y).sum()))
    return out, cols


def main():
    import statsmodels.formula.api as smf
    sys.path.insert(0, os.path.join(HERE, "..", "cluster")); import cluster_validity as CV
    os.makedirs(O, exist_ok=True)
    E = pd.read_csv(os.path.join(ESS, "events.csv")); E = E[[os.path.exists(os.path.join(ESS, f"{i}.npz")) for i in E.id]]
    with Pool(24, initializer=_init) as p:
        S = pd.DataFrame([x for y in p.map(_measure, E.id, chunksize=16) for x in y])
        A = pd.DataFrame([x for y in p.map(_approach, E.to_dict("records"), chunksize=16) for x in y])
    S = S.merge(A, on=["id", "sta", "cha"], how="left")
    fits = point_fits(); S = reduce(S, fits)
    S["rank"] = S.groupby("id").d_km.rank(method="first")
    S.to_parquet(os.path.join(O, "stations.parquet"), index=False)
    V = event_table(S)
    Mo, cols = ref_models()
    for name, m in Mo.items():
        V[f"p_{name}"] = m["model"].predict_proba(V[cols].values)[:, 1]
    halves = {}
    for h, sel in (("odd", S["rank"] % 2 == 1), ("even", S["rank"] % 2 == 0)):
        Vh = event_table(S[sel])
        for name, m in Mo.items():
            Vh[f"p_{name}"] = m["model"].predict_proba(Vh[cols].values)[:, 1]
        halves[h] = Vh.set_index("id")
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "t", "M", "surf_elev_km", "d_summit_km"])
    Sc = pd.read_parquet(os.path.join(W, "scoring", "scores.parquet"), columns=["id", "tier_A", "p_A"])
    I = pd.read_parquet("/data/wsd01/ak287/subtype/infra_scan/direct/events.parquet", columns=["id", "fire", "sens"])
    V = V.merge(C, on="id", how="left").merge(Sc, on="id", how="left").merge(I, on="id", how="left")
    V["month"] = pd.to_datetime(V.t, utc=True).dt.month; V["year"] = pd.to_datetime(V.t, utc=True).dt.year
    V["cls"] = np.where(V.p_Q < 0.2, np.where(V.p_I > 0.8, "summit-LF-like", np.where(V.p_I < 0.2, "icequake-like", "quake-like (?)")),
                np.where(V.p_Q > 0.8, np.where(V.p_F > 0.8, "flow-like", np.where(V.p_F < 0.2, "fall-like", "mass movement (?)")), "uncertain"))
    V.to_parquet(os.path.join(O, "events.parquet"), index=False)
    res = dict(n=len(V), ref_auc={k: dict(auc=v["auc"], n_pos=v["n_pos"], n_neg=v["n_neg"]) for k, v in Mo.items()},
               classes=V.cls.value_counts(normalize=True).round(3).to_dict(), classes_n=V.cls.value_counts().to_dict())
    rep = {}
    for name in Mo:
        j = halves["odd"].index.intersection(halves["even"].index)
        rep[name] = round(float(pd.Series(halves["odd"].loc[j, f"p_{name}"]).corr(pd.Series(halves["even"].loc[j, f"p_{name}"]), method="spearman")), 3)
    res["repeat_odd_even"] = rep
    win = V.month.isin([12, 1, 2, 3, 4]); summ = V.month.isin([7, 8, 9, 10])
    res["season"] = {c: dict(winter_share=round(float(win[V.cls == c].mean()), 3), summer_share=round(float(summ[V.cls == c].mean()), 3)) for c in V.cls.unique()}
    res["season_all"] = dict(winter_share=round(float(win.mean()), 3), summer_share=round(float(summ.mean()), 3))
    res["elev_median"] = V.groupby("cls").surf_elev_km.median().round(2).to_dict()
    res["M_median"] = V.groupby("cls").M.median().round(2).to_dict()
    res["by_tierA"] = pd.crosstab(V.tier_A, V.cls, normalize="index").round(3).to_dict(orient="index")
    H = V[(V.year >= 2020) & (V.sens >= 0.5)]
    res["heard_by_class_2020plus_audible"] = H.groupby("cls").fire.agg(["count", "mean"]).round(3).to_dict(orient="index")
    res["motion_by_class"] = V.groupby("cls").motion.agg(["count", "median"]).round(3).to_dict(orient="index")
    res["share_by_year"] = pd.crosstab(V.year, V.cls, normalize="index").round(3).to_dict(orient="index")
    X = V[cols].dropna().values; X = (X - X.mean(0)) / X.std(0)
    res["validity"] = CV.metrics(X, np.random.default_rng(0), "physics")
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    print("PC_DONE", flush=True)


if __name__ == "__main__":
    main()
