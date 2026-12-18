"""Acoustic share of su, 2010-2025, from the seismic shape alone, trained on the infrasound labels (infra_labels).

Per event the score is too weak for a label (AUC 0.70; at the catalog's ~6% acoustic rate most high scores would be
wrong), so only group shares are estimated, by adjusted classify-and-count on the mean score:
    share_g = (mean score in group g - m0) / (m1 - m0)
m1, m0 = mean out-of-fold score of the heard and the silent labelled events. "Acoustic" = looks like an su heard on
>= 4 infrasound arrays (rockfall, ice fall, some summit LF; not snow avalanches).

  score   the K month-grouped CV models of infra_labels (seis features only, no location or size), refitted here; a
          labelled event gets its out-of-fold score, every other sample su the mean of the K models
  domain  the label domain: located, <= 10 km from the summit, M >= 0 (sample su, weighted to the pool by pool_w)
  groups  year, month (Pacific), sector, elevation band, distance band, M bin, k = 4 cluster
  trend   slope of the yearly share 2010-2021 per decade; step = Sep 2022-2025 minus Jan 2019-Aug 2022, same calendar
          months (the Sep 2022 seismic network change made steps in other shape shares, kind_patterns)
  check   2020+ events also in the infrasound scan: acoustic share vs the geometry-corrected infrasound ratio
          (fire rate / sensitivity, infra_geometry) by elevation and distance band
  95% CI: bootstrap of labelled months (m1, m0) and of catalogue days (group means) together
  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/subtype/acoustic_score.py
Out: /data/wsd01/ak287/subtype/infra_scan/acoustic/ (scores.parquet, result.json)
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infra_labels as L                                       # noqa: E402

O = os.path.join(L.IS.D, "acoustic")
TZ, NB, SEED = "America/Los_Angeles", 300, 0
STEP = pd.Timestamp("2022-09-01", tz="UTC")
EB = ([0, 2.0, 2.5, 3.0, 3.5, 5], ["<2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", ">3.5"])
DB = ([0, 1, 2, 4, 6, 10], ["0-1", "1-2", "2-4", "4-6", "6-10"])
MB = ([-1, 0.5, 1.0, 1.5, 9], ["0-0.5", "0.5-1.0", "1.0-1.5", ">1.5"])


def scores(X, seis, S):
    """Out-of-fold score for labelled events, mean of the fold models for the rest."""
    oof = np.full(len(X), np.nan); P = np.zeros(len(S))
    for tr, te in GroupKFold(L.K).split(X, X.y, X.episode):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=L.SEED)
        m.fit(X.loc[tr, seis], X.y[tr]); oof[te] = m.predict_proba(X.loc[te, seis])[:, 1]
        P += m.predict_proba(S[seis])[:, 1] / L.K
    s = pd.Series(P, index=S.id); s.loc[X.id] = oof
    return oof, s


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    X, seis = L.data()
    F = pd.read_parquet(os.path.join(L.W, "source_features.parquet"))
    oof, s = scores(X, seis, F)
    C = pd.read_parquet(os.path.join(L.W, "catalog_columns.parquet"))
    D = C[C.id.isin(F.id)].copy(); D["score"] = D.id.map(s)
    D[["id", "t", "score"]].to_parquet(os.path.join(O, "scores.parquet"), index=False)
    D = D[(D.loc_basis == "catalog") & (D.d_summit_km <= 10) & (D.M >= 0)].reset_index(drop=True)
    lt = D.t.dt.tz_convert(TZ)
    D["year"], D["month"], D["day"] = lt.dt.year, lt.dt.month, lt.dt.floor("D")
    D["eb"] = pd.cut(D.surf_elev_km, EB[0], labels=EB[1]).astype(str); D["db"] = pd.cut(D.d_summit_km, DB[0], labels=DB[1]).astype(str)
    D["mb"] = pd.cut(D.M, MB[0], labels=MB[1]).astype(str); D["cluster"] = D.src_cluster.astype("Int64").astype(str)
    y = X.y.to_numpy(); m1, m0 = oof[y == 1].mean(), oof[y == 0].mean()
    print(f"{len(D)} domain su; m1 {m1:.3f} m0 {m0:.3f}; labelled AUC {L.auc(oof[y == 1], oof[y == 0]):.3f}", flush=True)

    groups = ["year", "month", "sector", "eb", "db", "mb", "cluster"]
    codes = {g: pd.factorize(D[g])[0] for g in groups}; names = {g: pd.factorize(D[g])[1] for g in groups}
    sc, w0 = D.score.to_numpy(), D.pool_w.to_numpy()
    dcode, dn = pd.factorize(D.day); lab_ep, lab_n = pd.factorize(X.episode)
    c_pre = ((D.t >= pd.Timestamp("2019-01-01", tz="UTC")) & (D.t < STEP)).to_numpy(); c_post = (D.t >= STEP).to_numpy()
    mo = D.month.to_numpy(); yr = D.year.to_numpy()

    def est(wd, wl):
        w = w0 * wd[dcode]
        a1 = np.average(oof[y == 1], weights=wl[lab_ep][y == 1]); a0 = np.average(oof[y == 0], weights=wl[lab_ep][y == 0])
        out = {"all": (np.sum(w * sc) / np.sum(w) - a0) / (a1 - a0)}
        for g in groups:
            num = np.bincount(codes[g], w * sc, len(names[g])); den = np.bincount(codes[g], w, len(names[g]))
            out[g] = (num / np.where(den > 0, den, np.nan) - a0) / (a1 - a0)
        ys = dict(zip(names["year"], out["year"])); yy = np.arange(2010, 2022)
        out["slope"] = np.polyfit(yy, [ys[v] for v in yy], 1)[0] * 10
        st = []
        for k in range(1, 13):
            a, b = c_pre & (mo == k), c_post & (mo == k)
            st.append(np.sum((w * sc)[b]) / np.sum(w[b]) - np.sum((w * sc)[a]) / np.sum(w[a]))
        out["step_2022"] = np.nanmean(st) / (a1 - a0)
        return out

    obs = est(np.ones(len(dn)), np.ones(len(lab_n)))
    B = [est(np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn)).astype(float),
             np.bincount(rng.integers(len(lab_n), size=len(lab_n)), minlength=len(lab_n)).astype(float)) for _ in range(NB)]

    def ci(k, i=None):
        v = [b[k] if i is None else b[k][i] for b in B]
        return np.round(np.nanpercentile(v, [2.5, 97.5]), 3).tolist()
    res = dict(n=len(D), m1=round(m1, 4), m0=round(m0, 4), all=dict(share=round(obs["all"], 3), ci=ci("all")),
               slope_per_decade_2010_21=dict(v=round(obs["slope"], 3), ci=ci("slope")), step_2022=dict(v=round(obs["step_2022"], 3), ci=ci("step_2022")))
    print("all", res["all"], "slope/decade 2010-21", res["slope_per_decade_2010_21"], "step 2022", res["step_2022"], flush=True)
    for g in groups:
        order = np.argsort(names[g].astype(str)) if g not in ("year", "month") else np.argsort(names[g].astype(int))
        res[g] = {str(names[g][i]): dict(n=int((codes[g] == i).sum()), share=round(float(obs[g][i]), 3), ci=ci(g, i)) for i in order}
        print(g, {k: (v["share"], v["ci"]) for k, v in res[g].items()}, flush=True)

    # consistency with the infrasound itself (2020+, events in the infrasound scan)
    G = pd.read_parquet(os.path.join(L.IS.D, "geometry", "events.parquet"), columns=["id", "fires", "sens"])
    J = D.merge(G, on="id")
    chk = {}
    for g in ["eb", "db"]:
        t = J.groupby(g).agg(n=("id", "size"), acoustic=("score", "mean"), fire=("fires", "mean"), sens=("sens", "mean"))
        t["acoustic"] = (t.acoustic - m0) / (m1 - m0); t["infra_ratio"] = t.fire / t.sens
        chk[g] = t.round(3).reset_index().to_dict("records")
        chk[g + "_corr"] = round(float(np.corrcoef(t.acoustic, t.infra_ratio)[0, 1]), 3)
        print("check", g, t.round(3).to_dict("index"), "corr", chk[g + "_corr"], flush=True)
    res["check_vs_infrasound"] = chk
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
