"""How often is a catalog event the model calls "snow avalanche" really something else? (ledger C81)

Two independent estimates on the 500 largest unlabelled Rainier su (apply.py candidates, M 1.19-2.86):
  1. Confusion correction: episode-held-out CV on references v2 (rebuild_refs.py) gives P(called class j | true class k).
     The candidates' called-class counts n = N * pi @ C are solved for the true mix pi (non-negative least squares,
     rock/ice fall merged: 6 classes are not separable). Avalanche precision = pi_aval C[aval, aval] / share called aval.
     Bootstrap over reference events (within class, all seeds pooled) and candidates. Rock/ice fall and avalanche are
     too alike for this to be identified alone (range 0-100%), so 1b pins the rock/ice-fall share to C80 (M >= 1: 0.20,
     90% 0.13-0.32) and solves for the rest.
  2. Infrasound (candidates since Jul 2020, rule results from catalog_infra.py): rock/ice falls fire the arrival rule,
     avalanches never did (0/13), so the firing rate among avalanche calls gives their rock/ice-fall share
     s = (f - q) / (h - q) as in C80.
  3. Season: avalanche calls modelled as a x (reference-avalanche months) + (1 - a) x (other candidates' months), MLE a.
     Biased low if summer high-elevation avalanches exist but are missing from the (winter-observed) references.
Model: the same random forest as the CV, trained on all references v2, long + multi-station features.

  ~/miniconda3/envs/surface/bin/python src/subtype/aval_false_alarm.py
Out: data/subtype/aval_false_alarm.txt, aval_false_alarm.csv
"""
import os, sys
import numpy as np, pandas as pd
from scipy.optimize import nnls

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F
from rebuild_refs import recall, COLS, N_REP
from catalog_infra import H, NH, Q, NQ, OUT

A = "snow avalanche"
MERGE = {"rockfall": "rock/ice fall", "ice fall": "rock/ice fall"}
B = 2000


def fit_predict(V, X):
    from sklearn.ensemble import RandomForestClassifier
    med = V[COLS].median()
    m = RandomForestClassifier(n_estimators=400, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=16)
    m.fit(V[COLS].fillna(med), V.cls)
    return m.predict(X[COLS].fillna(med)), m.predict_proba(X[COLS].fillna(med)).max(1)


def unmix(C, share):
    """True class mix pi >= 0, sum 1, with pi @ C ~ share (sum constraint as a heavily weighted extra row)."""
    w = 100.0
    pi, _ = nnls(np.vstack([C.T, w * np.ones(len(C))]), np.append(share, w))
    return pi / pi.sum()


def precision(C, share, k):
    pi = unmix(C, share)
    from_cls = pi * C[:, k] / max(share[k], 1e-9)          # where the avalanche calls come from (sums to ~1)
    return pi, from_cls


def real_share_pinned(C, share, k, r, pr):
    """Avalanche precision with the rock/ice-fall share fixed at pr; the other classes solved as in unmix."""
    o = [i for i in range(len(C)) if i != r]
    w = 100.0
    pi_o, _ = nnls(np.vstack([C[o].T, w * np.ones(len(o))]), np.append(share - pr * C[r], w * (1 - pr)))
    pi = np.zeros(len(C)); pi[o] = pi_o * (1 - pr) / max(pi_o.sum(), 1e-9); pi[r] = pr
    return pi[k] * C[k, k] / max(share[k], 1e-9), pi


def season_mix(cm, rm, om):
    mon = lambda v: np.bincount(v, minlength=13)[1:] + 0.5
    rr, oo, c = mon(rm) / mon(rm).sum(), mon(om) / mon(om).sum(), mon(cm) - 0.5
    a = np.linspace(0, 1, 201)
    return a[int(np.argmax([(c * np.log(x * rr + (1 - x) * oo)).sum() for x in a]))]


def main():
    V = pd.read_csv(os.path.join(F.W, "features_v2.csv"))
    V["cls"] = V.cls.replace(MERGE)
    preds = np.concatenate([recall(V, True, s) for s in range(N_REP)])
    truth = np.tile(V.cls.to_numpy(), N_REP)
    cls = sorted(V.cls.unique()); k = cls.index(A)
    conf = pd.crosstab(pd.Categorical(truth, cls), pd.Categorical(preds, cls), normalize="index", dropna=False)
    C = conf.to_numpy()

    X = pd.read_csv(os.path.join(F.W, "features_cands.csv"))
    P0 = pd.read_csv(os.path.join(F.REPO, "data", "subtype", "cands_pred.csv"))[["id", "t0", "M", "month"]]
    X = X.merge(P0, on="id")
    X["pred"], X["p_pred"] = fit_predict(V, X)
    share = X.pred.value_counts(normalize=True).reindex(cls, fill_value=0).to_numpy()
    pi, from_cls = precision(C, share, k)

    rng = np.random.default_rng(0)
    bs = []
    idx = {c: np.flatnonzero(truth == c) for c in cls}
    pv = X.pred.to_numpy()
    for _ in range(B):
        tb = np.concatenate([rng.choice(i, len(i) // N_REP) for i in idx.values()])
        Cb = pd.crosstab(pd.Categorical(truth[tb], cls), pd.Categorical(preds[tb], cls), normalize="index", dropna=False).to_numpy()
        sb = pd.Series(rng.choice(pv, len(pv))).value_counts(normalize=True).reindex(cls, fill_value=0).to_numpy()
        _, fb = precision(Cb, sb, k)
        bs.append(fb)
    bs = np.array(bs)
    r = cls.index("rock/ice fall")
    pinned = {pr: real_share_pinned(C, share, k, r, pr)[0] for pr in (0.13, 0.20, 0.32)}
    bp = []
    for _ in range(B):
        tb = np.concatenate([rng.choice(i, len(i) // N_REP) for i in idx.values()])
        Cb = pd.crosstab(pd.Categorical(truth[tb], cls), pd.Categorical(preds[tb], cls), normalize="index", dropna=False).to_numpy()
        sb = pd.Series(rng.choice(pv, len(pv))).value_counts(normalize=True).reindex(cls, fill_value=0).to_numpy()
        bp.append(real_share_pinned(Cb, sb, k, r, float(np.clip(rng.normal(0.21, 0.058), 0, 1)))[0])
    T = pd.DataFrame(dict(true_mix=pi, called_aval_rate=C[:, k], share_of_aval_calls=from_cls,
                          ci90_lo=np.percentile(bs, 5, 0), ci90_hi=np.percentile(bs, 95, 0)), index=cls).round(3)

    # 2. infrasound on the candidates since Jul 2020
    I = pd.read_csv(os.path.join(OUT, "catalog_infra.csv"))[["id", "fires", "n_coh"]]
    J = X.merge(I, on="id")
    g = J.groupby("pred").fires.agg(n="size", fires="sum", fire_rate="mean").round(2)
    fa = J[J.pred == A].fires.to_numpy()
    f = fa.mean() if len(fa) else np.nan
    sb = [(rng.choice(fa, len(fa)).mean() - rng.binomial(NQ, Q / NQ) / NQ) /
          max(rng.binomial(NH, H / NH) / NH - rng.binomial(NQ, Q / NQ) / NQ, 1e-3) for _ in range(B)] if len(fa) else [np.nan]
    s_inf = (f - Q / NQ) / (H / NH - Q / NQ)

    called = X.pred.eq(A)
    ref_m = pd.to_datetime(V[V.cls == A].t0, utc=True, format="ISO8601").dt.tz_convert("US/Pacific").dt.month.to_numpy()
    cm, om = X[called].month.to_numpy(), X[~called].month.to_numpy()
    a0 = season_mix(cm, ref_m, om)
    ba = [season_mix(rng.choice(cm, len(cm)), rng.choice(ref_m, len(ref_m)), rng.choice(om, len(om))) for _ in range(B)]
    month = X[called].month.value_counts().reindex(range(1, 13), fill_value=0)
    ref_month = pd.to_datetime(V[V.cls == A].t0, utc=True, format="ISO8601").dt.tz_convert("US/Pacific").dt.month
    ref_month = ref_month.value_counts().reindex(range(1, 13), fill_value=0)
    X.drop(columns=COLS).to_csv(os.path.join(OUT, "aval_false_alarm.csv"), index=False)

    L = [f"model called 'snow avalanche' for {called.sum()} of {len(X)} candidates (largest unlabelled Rainier su, M {X.M.min():.2f}-{X.M.max():.2f})",
         f"  of those, confident (p >= 0.6): {(called & (X.p_pred >= 0.6)).sum()}",
         "",
         "1. confusion correction (episode-held-out CV on references v2, rock/ice fall merged)",
         "   called_aval_rate = share of each true class the model calls avalanche; true_mix = solved candidate mix;",
         "   share_of_aval_calls = where the avalanche calls come from (90% bootstrap range)",
         T.to_string(),
         f"   => really avalanches: {T.loc[A, 'share_of_aval_calls']:.0%} ({T.loc[A, 'ci90_lo']:.0%}-{T.loc[A, 'ci90_hi']:.0%}); "
         f"wrong: {1 - T.loc[A, 'share_of_aval_calls']:.0%}",
         "",
         "1b. same, rock/ice-fall share pinned to C80 (0.13 / 0.20 / 0.32): really avalanches "
         + " / ".join(f"{v:.0%}" for v in pinned.values())
         + f"; bootstrap (CV, candidates, rock/ice share) median {np.median(bp):.0%}, 90% {np.percentile(bp, 5):.0%}-{np.percentile(bp, 95):.0%}",
         "",
         f"2. infrasound arrival rule, candidates since {pd.Timestamp('2020-07-14').date()} (rock/ice falls fire {H}/{NH}, avalanches 0/13, quakes {Q}/{NQ})",
         g.to_string(),
         f"   rock/ice-fall share among avalanche calls: {max(s_inf, 0):.0%} (90% {max(np.percentile(sb, 5), 0):.0%}-{min(np.percentile(sb, 95), 1):.0%}), n = {len(fa)}",
         f"   confusion-correction value for comparison: {T.loc['rock/ice fall', 'share_of_aval_calls']:.0%}",
         "",
         "3. month (Pacific) of avalanche calls vs reference avalanches",
         pd.DataFrame(dict(called=month, references=ref_month, other_candidates=np.bincount(om, minlength=13)[1:])).T.to_string(),
         f"   season mixture: really avalanches a = {a0:.0%} (90% {np.percentile(ba, 5):.0%}-{np.percentile(ba, 95):.0%})"]
    s = "\n".join(L) + "\n"
    open(os.path.join(OUT, "aval_false_alarm.txt"), "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
