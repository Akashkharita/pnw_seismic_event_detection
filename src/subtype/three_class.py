"""Three kinds of su from two independent label sources: acoustic (heard on infrasound), repeating (PNSN REDPy) and
other. Shares are estimated only where both labels exist, so the score is never applied outside the label domain
(the acoustic_score extrapolation failed: the score tracked location and gave negative shares).

Domain: clustering-sample su in the infrasound scan (since 14 Jul 2020, located, <= 10 km from the summit, M >= 0).
  A acoustic    n_coh >= POS_N infrasound arrays, no REDPy match
  R repeating   REDPy match (redpy_check), n_coh < POS_N
  O other       n_coh == 0 with infrasound sensitivity >= NEG_S, no REDPy match (contains repeaters REDPy missed)
Location balance: each class is weighted to the domain's elevation x distance-band mix (weights clipped at W_MAX), so
the location carried by the seismic features cannot separate the classes; check: a location + M only model on the
weighted labels should give AUC ~0.5.
Model: HistGradientBoosting, 3 classes, seismic source features only, CV grouped by calendar month (K folds).
Shares: per group, mean class probabilities q; solve q = p M for p (M[i, j] = mean out-of-fold probability of class j
for true class i), p >= 0 and sum 1 (NNLS with a sum row); the unconstrained solution is kept too, its negative
entries flag groups where the mixture model does not fit. 95% CI: bootstrap of labelled months and catalogue days.
Check: acoustic share by elevation and distance band vs the geometry-corrected infrasound ratio (fire / sensitivity).
  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/subtype/three_class.py
Out: /data/wsd01/ak287/subtype/infra_scan/three_class/ (events.parquet, result.json)
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.optimize import nnls
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infra_labels as L                                       # noqa: E402

O = os.path.join(L.IS.D, "three_class")
CLS = ["A", "R", "O"]
W_MAX, NB, SEED, TZ = 10.0, 200, 0, "America/Los_Angeles"
EB = ([0, 2.5, 3.0, 3.5, 5], ["<2.5", "2.5-3.0", "3.0-3.5", ">3.5"])
DB = ([0, 1, 2, 4, 10], ["0-1", "1-2", "2-4", "4-10"])


def data():
    E = pd.read_parquet(os.path.join(L.IS.D, "geometry", "events.parquet"))
    F = pd.read_parquet(os.path.join(L.W, "source_features.parquet"))
    seis = json.load(open(os.path.join(L.W, "source_tests_honest.json")))["sets"]["all_ok"]
    Rm = pd.read_parquet(os.path.join(L.IS.D, "redpy", "matches.parquet"), columns=["id", "match"])
    C = pd.read_parquet(os.path.join(L.W, "catalog_columns.parquet"), columns=["id", "t", "src_cluster", "pool_w"])
    D = E.merge(F[["id"] + seis], on="id").merge(Rm, on="id", how="left").merge(C, on="id")
    D["match"] = D.match.fillna(False).astype(bool)
    D["cls"] = np.select([(D.n_coh >= L.POS_N) & ~D.match, D.match & (D.n_coh < L.POS_N), (D.n_coh == 0) & (D.sens >= L.NEG_S) & ~D.match],
                         CLS, "")
    lt = D.t.dt.tz_convert(TZ)
    D["year"], D["month"], D["day"], D["ym"] = lt.dt.year, lt.dt.month, lt.dt.floor("D"), lt.dt.strftime("%Y-%m")
    D["eb"] = pd.cut(D.surf_elev_km, EB[0], labels=EB[1]).astype(str); D["db"] = pd.cut(D.d_summit_km, DB[0], labels=DB[1]).astype(str)
    D["loc_bin"] = D.eb + "|" + D.db
    D["cluster"] = D.src_cluster.astype("Int64").astype(str)
    return D.reset_index(drop=True), seis


def balance(D, lab):
    """Weight each class to the domain's location-bin mix."""
    target = D.loc_bin.value_counts(normalize=True)
    w = np.zeros(len(lab))
    for c in CLS:
        m = (lab.cls == c).to_numpy(); have = lab.loc_bin[m].value_counts(normalize=True)
        w[m] = (lab.loc_bin[m].map(target) / lab.loc_bin[m].map(have)).clip(upper=W_MAX).to_numpy()
    return w


def wauc(s, y, w):
    o = np.argsort(s); s, y, w = s[o], y[o], w[o]
    cw1, cw0 = np.cumsum(w * y), np.cumsum(w * (1 - y))
    return float(np.sum(w * (1 - y) * (cw1[-1] - cw1)) / (cw1[-1] * cw0[-1])) if cw1[-1] and cw0[-1] else np.nan


def fit_cv(lab, cols, w, Xall=None):
    y = lab.cls.map({c: i for i, c in enumerate(CLS)}).to_numpy()
    oof = np.zeros((len(lab), 3)); P = np.zeros((len(Xall), 3)) if Xall is not None else None
    for tr, te in GroupKFold(L.K).split(lab, y, lab.ym):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=300, l2_regularization=1.0, random_state=L.SEED)
        m.fit(lab.iloc[tr][cols], y[tr], sample_weight=w[tr]); oof[te] = m.predict_proba(lab.iloc[te][cols])
        if Xall is not None:
            P += m.predict_proba(Xall[cols]) / L.K
    return y, oof, P


def solve(q, M):
    A = np.vstack([M.T, 100 * np.ones(3)]); b = np.r_[q, 100]
    return nnls(A, b)[0], np.linalg.lstsq(A, b, rcond=None)[0]


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    D, seis = data()
    lab = D[D.cls != ""].reset_index(drop=True); w = balance(D, lab)
    print(len(D), "domain su;", lab.cls.value_counts().to_dict(), "months", lab.ym.nunique(), flush=True)
    y, oof, _ = fit_cv(lab, ["surf_elev_km", "d_summit_km", "M"], w)
    loc_auc = {c: round(wauc(oof[:, i], (y == i).astype(float), w), 3) for i, c in enumerate(CLS)}
    y, oof, P = fit_cv(lab, seis, w, D)
    auc = {c: round(wauc(oof[:, i], (y == i).astype(float), w), 3) for i, c in enumerate(CLS)}
    conf = pd.crosstab(pd.Series(np.array(CLS)[y], name="true"), pd.Series(np.array(CLS)[oof.argmax(1)], name="pred"), values=w, aggfunc="sum", normalize="index").round(3)
    print("location-only AUC (want ~0.5)", loc_auc, "\nseismic AUC", auc, "\n", conf, flush=True)
    idx = D.index[D.cls != ""]; P[idx] = oof                     # labelled events keep their out-of-fold probabilities
    D[["p_A", "p_R", "p_O"]] = P
    D[["id", "t", "cls", "p_A", "p_R", "p_O"]].to_parquet(os.path.join(O, "events.parquet"), index=False)

    groups = ["year", "month", "eb", "db", "sector", "cluster"]
    codes = {g: pd.factorize(D[g])[0] for g in groups}; names = {g: pd.factorize(D[g])[1] for g in groups}
    dcode, dn = pd.factorize(D.day); lcode, ln = pd.factorize(lab.ym)
    pw = D.pool_w.to_numpy()

    def est(wd, wl):
        ww = w * wl[lcode]
        M = np.array([np.average(oof[y == i], axis=0, weights=ww[y == i]) for i in range(3)])
        wt = pw * wd[dcode]; out = {}
        q = np.average(P, axis=0, weights=wt); out["all"] = solve(q, M)
        for g in groups:
            out[g] = []
            for k in range(len(names[g])):
                m = codes[g] == k
                out[g].append(solve(np.average(P[m], axis=0, weights=wt[m]), M) if wt[m].sum() > 0 else (np.full(3, np.nan),) * 2)
        return out, M

    (obs, M) = est(np.ones(len(dn)), np.ones(len(ln)))
    B = [est(np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn)).astype(float),
             np.bincount(rng.integers(len(ln), size=len(ln)), minlength=len(ln)).astype(float))[0] for _ in range(NB)]

    def row(o, bs):
        p, u = o
        lo, hi = np.nanpercentile([b[0] for b in bs], [2.5, 97.5], axis=0)
        return {c: dict(share=round(float(p[i]), 3), ci=[round(float(lo[i]), 3), round(float(hi[i]), 3)], unconstrained=round(float(u[i]), 3)) for i, c in enumerate(CLS)}
    res = dict(n=len(D), labels=lab.cls.value_counts().to_dict(), location_only_auc=loc_auc, seismic_auc=auc,
               confusion=conf.to_dict("index"), M=np.round(M, 3).tolist(), all=row(obs["all"], [b["all"] for b in B]))
    print("all", res["all"], flush=True)
    for g in groups:
        order = sorted(range(len(names[g])), key=lambda k: str(names[g][k]).zfill(4))
        res[g] = {str(names[g][k]): dict(n=int((codes[g] == k).sum()), **row(obs[g][k], [b[g][k] for b in B])) for k in order}
        bad = [k for k, v in res[g].items() if min(v[c]["unconstrained"] for c in CLS) < -0.05]
        print(g, {k: tuple(v[c]["share"] for c in CLS) for k, v in res[g].items()}, "| misfit:", bad, flush=True)

    chk = {}
    for g in ["eb", "db"]:
        t = D.groupby(g).agg(fire=("fires", "mean"), sens=("sens", "mean"))
        t["infra_ratio"] = t.fire / t.sens; t["acoustic"] = [res[g][k]["A"]["share"] for k in t.index]
        chk[g] = t.round(3).reset_index().to_dict("records"); chk[g + "_corr"] = round(float(np.corrcoef(t.acoustic, t.infra_ratio)[0, 1]), 3)
        print("check", g, t.round(3).to_dict("index"), "corr", chk[g + "_corr"], flush=True)
    res["check_vs_infrasound"] = chk
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
