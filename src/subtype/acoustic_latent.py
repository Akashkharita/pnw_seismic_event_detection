"""Acoustic share before 2020 from the seismic shape, fitted directly to the infrasound observation instead of to
labels (acoustic_score and three_class failed: labels select loud events and the score tracked location).

Latent model, 2020+ sample su in the infrasound scan (clustering sample with source features, ~5.9k):
    P(rule fires | x) = a(x) S + (1 - a(x)) Q
  a(x)  P(acoustic source | seismic shape + location + M), HistGradientBoosting fitted by EM on soft labels
  S     sensitivity, propagation model fitted on pairs with >= COND other coherent arrays (qs_check: COND = 4 is the
        best-calibrated: flat a_k for k = 2..6, S 0.61 vs 0.615 observed on 13 reference falls)
  Q     shifted-rule false-alarm rate, mean per n_infra bin (direct_shares)
  a(x) never sees the infrasound arrays, so it applies to su without infrasound (2010 - mid 2020).

Pre-set pass criteria (written before the run; all must pass before the pre-2020 shares are read):
  P1  held-out (calendar months, K folds) log-likelihood of the fire observations: full model > location + M only
      model, month-bootstrap 95% CI of the gain > 0 (the seismic shape adds information beyond location)
  P2  out-of-fold group shares (elevation, distance, M, sector, year) inside the direct-count 95% CI of the same
      events for >= 80% of groups with n >= 300
  P3  network change (Sep 2022): trained before, predicted after (and the reverse), the overall share inside the
      direct-count 95% CI of the predicted period
  P4  era shift: an era classifier (pre-2020 vs 2020+ domain su) on the model features, within elevation x distance
      bins, AUC <= 0.70 (else the pre-2020 seismic shape is too different to transfer)
Apply: all located sample su <= 10 km, M >= 0, 2010-2025, weighted to the pool (pool_w); yearly share, slope
2010-2025 per decade. 95% CI: day-block bootstrap with the K fold models as an ensemble (model spread included).

--bridge (after the first run failed P4 only, era AUC 0.72): the drift is in the slope and site features after the
Sep 2022 network change (2010-19 vs 2020-07..2022-08 era AUC 0.62; 2010-14 vs 2015-19 control 0.55), so train only on
2020-07..2022-08, the window whose seismic network matches the pre-2020 one. Same P1, P2 within it; P3 = predict
Sep 2022+ ; P4 = pre-2020 vs the training window.
  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/subtype/acoustic_latent.py [--bridge]
Out: /data/wsd01/ak287/subtype/infra_scan/latent/ or latent_bridge/ (events.parquet, train.parquet, result.json)
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infra_scan as IS                                        # noqa: E402
import qs_check as QC                                          # noqa: E402

O = os.path.join(IS.D, "latent")
W = "/data/wsd01/ak287/source/epoch"
COND, K, N_EM, NB, SEED, TZ = 4, 5, 15, 300, 0, "America/Los_Angeles"
LOC = ["surf_elev_km", "d_summit_km", "M"]
NET = pd.Timestamp("2022-09-01", tz="UTC")
EB = ([0, 2.0, 2.5, 3.0, 3.5, 5], ["<2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", ">3.5"])
DB = ([0, 1, 2, 4, 6, 10], ["0-1", "1-2", "2-4", "4-6", "6-10"])
MB = ([-1, 0.5, 1.0, 9], ["0-0.5", "0.5-1.0", ">1.0"])
GROUPS = ["eb", "db", "mb", "sector", "year"]


def gbm():
    return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, min_samples_leaf=100,
                                          l2_regularization=1.0, random_state=SEED)


def em(X, f, S, Q, cols):
    """Fit a(x) by EM; returns the fitted classifier."""
    a = np.full(len(X), 0.17); Xd = pd.concat([X[cols], X[cols]], ignore_index=True); yd = np.r_[np.ones(len(X)), np.zeros(len(X))]
    for _ in range(N_EM):
        l1 = a * np.where(f > 0, S, 1 - S); l0 = (1 - a) * np.where(f > 0, Q, 1 - Q)
        w = l1 / (l1 + l0)
        m = gbm().fit(Xd, yd, sample_weight=np.r_[w, 1 - w])
        a = m.predict_proba(X[cols])[:, 1]
    return m


def loglik(a, f, S, Q):
    p = np.clip(a * S + (1 - a) * Q, 1e-6, 1 - 1e-6)
    return f * np.log(p) + (1 - f) * np.log(1 - p)


def direct(f, S, Q, w):
    return (np.average(f, weights=w) - np.average(Q, weights=w)) / (np.average(S, weights=w) - np.average(Q, weights=w))


def bins(D):
    D["eb"] = pd.cut(D.surf_elev_km, EB[0], labels=EB[1]).astype(str); D["db"] = pd.cut(D.d_summit_km, DB[0], labels=DB[1]).astype(str)
    D["mb"] = pd.cut(D.M, MB[0], labels=MB[1]).astype(str)
    lt = D.t.dt.tz_convert(TZ); D["year"], D["ym"], D["day"] = lt.dt.year, lt.dt.strftime("%Y-%m"), lt.dt.floor("D")
    return D


def data():
    seis = json.load(open(os.path.join(W, "source_tests_honest.json")))["sets"]["all_ok"]
    F = pd.read_parquet(os.path.join(W, "source_features.parquet"))
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "t", "M", "loc_basis", "surf_elev_km", "d_summit_km", "sector", "pool_w"])
    D = bins(C.merge(F[["id"] + seis], on="id"))
    D = D[(D.loc_basis == "catalog") & (D.d_summit_km <= 10) & (D.M >= 0)].reset_index(drop=True)
    E = pd.read_parquet(os.path.join(IS.D, "direct", "events.parquet"), columns=["id", "fire", "q", "n_infra"])
    T = D.merge(E, on="id").reset_index(drop=True)
    # S (COND model) and Q (smoothed by number of arrays)
    P = pd.read_parquet(os.path.join(QC.G.O, "pairs.parquet"))
    P = P[P.id.isin(E.id)].reset_index(drop=True)
    p, _ = QC.model_p(P, COND)
    keep = P.id.isin(T.id).to_numpy()
    T["S"] = T.id.map(QC.sens_k(P[keep], p[keep])["S3"]).fillna(0).to_numpy()
    E["qs"] = E.q.groupby(pd.qcut(E.n_infra, 5, duplicates="drop")).transform("mean")
    T["Q"] = T.id.map(E.set_index("id").qs).fillna(E.q.mean()).to_numpy()
    return D, T, seis


def main(bridge=False):
    global O
    O = O + "_bridge" if bridge else O
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    D, T, seis = data()
    T_after = T[T.t >= NET].reset_index(drop=True)
    if bridge:
        T = T[T.t < NET].reset_index(drop=True)
    full = seis + LOC
    f, S, Q = T.fire.to_numpy(float), T.S.to_numpy(), T.Q.to_numpy()
    print(f"{len(D)} domain sample su; {len(T)} with infrasound (2020+); fire {f.mean():.4f} S {S.mean():.3f} Q {Q.mean():.4f}; "
          f"direct share {direct(f, S, Q, np.ones(len(T))):.3f}", flush=True)
    res = dict(n_domain=len(D), n_train=len(T), cond=COND, direct_all=round(float(direct(f, S, Q, np.ones(len(T)))), 3))

    # out-of-fold a(x), full and location-only
    oof = {"full": np.zeros(len(T)), "loc": np.zeros(len(T))}; folds = []
    for tr, te in GroupKFold(K).split(T, f, T.ym):
        for name, cols in [("full", full), ("loc", LOC)]:
            m = em(T.iloc[tr], f[tr], S[tr], Q[tr], cols)
            oof[name][te] = m.predict_proba(T.iloc[te][cols])[:, 1]
            if name == "full":
                folds.append(m)
        print("fold done", flush=True)
    T["a"] = oof["full"]; T["a_loc"] = oof["loc"]

    # P1
    gain = loglik(oof["full"], f, S, Q) - loglik(oof["loc"], f, S, Q)
    mcode, mn = pd.factorize(T.ym)
    gb = [np.sum(gain * np.bincount(rng.integers(len(mn), size=len(mn)), minlength=len(mn))[mcode]) for _ in range(NB)]
    hs = (S >= 0.5)
    p1 = dict(ll_gain=round(float(gain.sum()), 2), ci=np.round(np.percentile(gb, [2.5, 97.5]), 2).tolist(),
              auc_fire_hiS_full=round(float(roc_auc_score(f[hs], oof["full"][hs])), 3), auc_fire_hiS_loc=round(float(roc_auc_score(f[hs], oof["loc"][hs])), 3))
    p1["pass"] = bool(p1["ci"][0] > 0)
    print("P1", p1, flush=True)

    # P2
    dcode, dn = pd.factorize(T.day)
    boots = [np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode].astype(float) for _ in range(NB)]
    p2 = {}; inside = []
    for g in GROUPS:
        p2[g] = {}
        for k in sorted(T[g].astype(str).unique()):
            m = (T[g].astype(str) == k).to_numpy()
            dr = [direct(f[m], S[m], Q[m], w[m]) for w in boots if w[m].sum() > 0]
            lo, hi = np.percentile(dr, [2.5, 97.5]); model = float(oof["full"][m].mean())
            p2[g][k] = dict(n=int(m.sum()), model=round(model, 3), model_loc=round(float(oof["loc"][m].mean()), 3),
                            direct=round(float(direct(f[m], S[m], Q[m], np.ones(m.sum()))), 3), ci=[round(float(lo), 3), round(float(hi), 3)])
            if m.sum() >= 300:
                inside.append(lo <= model <= hi)
        print("P2", g, {k: (v["n"], v["model"], v["model_loc"], v["direct"], v["ci"]) for k, v in p2[g].items()}, flush=True)
    p2["frac_inside"] = round(float(np.mean(inside)), 3); p2["n_groups"] = len(inside); p2["pass"] = bool(np.mean(inside) >= 0.8)
    print("P2 inside", p2["frac_inside"], "of", len(inside), flush=True)

    # P3
    def transfer(A_, B_):
        m = em(A_, A_.fire.to_numpy(float), A_.S.to_numpy(), A_.Q.to_numpy(), full)
        pr = float(m.predict_proba(B_[full])[:, 1].mean())
        fb, sb, qb = B_.fire.to_numpy(float), B_.S.to_numpy(), B_.Q.to_numpy()
        bc, bn = pd.factorize(B_.day)
        dr = [direct(fb, sb, qb, np.bincount(rng.integers(len(bn), size=len(bn)), minlength=len(bn))[bc]) for _ in range(NB)]
        lo, hi = np.percentile(dr, [2.5, 97.5])
        return dict(predicted=round(pr, 3), direct=round(float(direct(fb, sb, qb, np.ones(len(B_)))), 3),
                    ci=[round(float(lo), 3), round(float(hi), 3)], pass_=bool(lo <= pr <= hi))
    if bridge:
        p3 = {"before->after": transfer(T, T_after)}
    else:
        p3 = {"before->after": transfer(T[T.t < NET], T[T.t >= NET]), "after->before": transfer(T[T.t >= NET], T[T.t < NET])}
    p3["pass"] = all(v["pass_"] for v in p3.values())
    print("P3", p3, flush=True)

    # P4 era shift within location bins
    Z = D[(D.t < pd.Timestamp("2020-01-01", tz="UTC")) | D.id.isin(T.id)].reset_index(drop=True)
    Z["era"] = Z.id.isin(T.id).astype(int); Z["lb"] = Z.eb + "|" + Z.db
    era = np.zeros(len(Z)); cols4 = seis + ["M", "surf_elev_km", "d_summit_km"]
    for tr, te in GroupKFold(K).split(Z, Z.era, Z.ym):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=SEED)
        m.fit(Z.iloc[tr][cols4], Z.era.iloc[tr]); era[te] = m.predict_proba(Z.iloc[te][cols4])[:, 1]
    ok = [i for i in Z.groupby("lb").indices.values() if Z.era.iloc[i].nunique() == 2 and len(i) >= 200]
    aucs = [roc_auc_score(Z.era.iloc[i], era[i]) for i in ok]
    p4 = dict(auc_within_location=round(float(np.average(aucs, weights=[len(i) for i in ok])), 3), auc_overall=round(float(roc_auc_score(Z.era, era)), 3))
    p4["pass"] = bool(p4["auc_within_location"] <= 0.70)
    print("P4", p4, flush=True)
    res.update(P1=p1, P2=p2, P3=p3, P4=p4, all_pass=bool(p1["pass"] and p2["pass"] and p3["pass"] and p4["pass"]))
    print("ALL PASS" if res["all_pass"] else "NOT ALL PASS", flush=True)

    # apply (fold ensemble), weighted to the pool
    A = np.array([m.predict_proba(D[full])[:, 1] for m in folds])
    D["a"] = A.mean(0)
    w0 = D.pool_w.to_numpy(); ycode, yn = pd.factorize(D.year); dcode, dn = pd.factorize(D.day)
    yrs = sorted(yn)

    def yearly(a, w):
        s = np.bincount(ycode, w * a, len(yn)) / np.bincount(ycode, w, len(yn)); d = dict(zip(yn, s))
        return np.array([d[y] for y in yrs])
    obs = yearly(D.a.to_numpy(), w0)
    B = []
    for _ in range(NB):
        wd = np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode]
        B.append(yearly(A[rng.integers(len(folds))], w0 * wd))
    B = np.array(B); lo, hi = np.percentile(B, [2.5, 97.5], axis=0)
    sl = lambda v: np.polyfit(yrs, v, 1)[0] * 10
    sb = np.array([sl(b) for b in B])
    res["yearly"] = {int(y): dict(n=int((D.year == y).sum()), share=round(float(obs[i]), 3), ci=[round(float(lo[i]), 3), round(float(hi[i]), 3)]) for i, y in enumerate(yrs)}
    res["slope_per_decade"] = dict(v=round(float(sl(obs)), 3), ci=np.round(np.percentile(sb, [2.5, 97.5]), 3).tolist())
    pre = (D.year < 2020).to_numpy(); post = ~pre
    res["pre2020"] = round(float(np.average(D.a[pre], weights=w0[pre])), 3); res["post2020"] = round(float(np.average(D.a[post], weights=w0[post])), 3)
    print("yearly", {y: (v["share"], v["ci"]) for y, v in res["yearly"].items()}, "\nslope/decade", res["slope_per_decade"],
          "pre2020", res["pre2020"], "post2020", res["post2020"], flush=True)
    D[["id", "t", "a"]].to_parquet(os.path.join(O, "events.parquet"), index=False)
    T[["id", "fire", "S", "Q", "a", "a_loc"]].to_parquet(os.path.join(O, "train.parquet"), index=False)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    main("--bridge" in sys.argv)
