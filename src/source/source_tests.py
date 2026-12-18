"""Source characterisation, step 3: an honest test of the step-2 source features on the Rainier reference events.

source_features.py gave per-feature AUCs with an event bootstrap. The references are few episodes (rockfall: 10 Nisqually
events in June-July 2011, 10 flow-log events in summer 2022; snow avalanches: 6 flow-log events in January 2022), and
11 features x 3 pairs were tried, so those AUCs are optimistic. Here:
  unit        episode = same class, gap < EPISODE_D days (as src/subtype/rebuild_refs.py, but class-pure so that
              labels can be permuted per episode)
  per feature AUC; 95% CI from an episode bootstrap (resample episodes within each class); p from N_PERM episode-label
              permutations (two-sided, |AUC - 0.5|); Holm correction over the features of each pair
  combined    logistic regression (standardised, L2, C = 1) on pre-set feature sets, leave-one-episode-out (episodes
              of any class within EPISODE_D days held out together) -> out-of-sample AUC, p from N_PERM_CLF episode-label
              permutations of the whole procedure
                path_pass  features with max |rho| < 0.2 in the path test (source_tests.json)
                all_ok     every feature with max |rho| <= 0.3 (all but src_816_48)
  season      the rockfall references are summer, the avalanches winter. On the sample su, AUC of each feature between
              summer (Jun-Sep) and winter (Dec-Mar) events: a feature that separates the references in the same
              direction as the seasons may be measuring the season (snow cover, ground, noise), not the source.
  references: W/refs_used.csv (source_features.py; with the NPS events) -> 'pairs'; without them -> 'pairs_no_nps'
  ~/miniconda3/envs/surface/bin/python src/source/source_tests.py
Out: W/source_tests_honest.json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
from source_features import FEATS                              # noqa: E402

EPISODE_D, N_BOOT, N_PERM, N_PERM_CLF, SEED = 14, 2000, 5000, 500, 0
MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]
PAIRS = {"rockfall vs snow avalanche": (["rockfall"], ["snow avalanche"]),
         "mass movement vs icequake": (MM, ["icequake"]),
         "mass movement vs summit LF": (MM, ["summit LF"])}


def chain(t, gap_days):
    """Episode number per event: sorted times closer than gap_days chain together."""
    t = pd.to_datetime(pd.Series(t), utc=True, format="ISO8601")
    o = t.sort_values()
    g = (o.diff().dt.total_seconds().fillna(1e12) > gap_days * 86400).cumsum()
    return g.reindex(t.index).to_numpy()


def auc(a, b):
    return float((a[:, None] > b[None, :]).mean() + 0.5 * (a[:, None] == b[None, :]).mean())


def feature_test(D, f, rng):
    """AUC (class a > class b), episode-bootstrap CI and episode-permutation p for one feature."""
    D = D[np.isfinite(D[f])]
    ua = D[D.y == 1].groupby("unit")[f].apply(np.asarray); ub = D[D.y == 0].groupby("unit")[f].apply(np.asarray)
    if len(ua) < 2 or len(ub) < 2:
        return None
    x = auc(np.concatenate(ua.to_list()), np.concatenate(ub.to_list()))
    bs = [auc(np.concatenate(rng.choice(ua.to_numpy(), len(ua))), np.concatenate(rng.choice(ub.to_numpy(), len(ub)))) for _ in range(N_BOOT)]
    units = pd.concat([ua, ub]); na = len(ua); null = np.empty(N_PERM)
    for i in range(N_PERM):
        k = rng.permutation(len(units))
        null[i] = auc(np.concatenate(units.iloc[k[:na]].to_list()), np.concatenate(units.iloc[k[na:]].to_list()))
    p = float((np.abs(null - 0.5) >= abs(x - 0.5) - 1e-12).mean())
    return dict(auc=round(x, 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], p=p,
                n=[int(sum(map(len, ua))), int(sum(map(len, ub)))], episodes=[len(ua), len(ub)])


def holm(ps):
    k = sorted(ps, key=ps.get); m = len(k); out, run = {}, 0.0
    for i, f in enumerate(k):
        run = max(run, min(1.0, (m - i) * ps[f])); out[f] = round(run, 4)
    return out


def loeo_auc(D, cols, y, groups):
    from sklearn.linear_model import LogisticRegression
    s = np.full(len(D), np.nan)
    X = D[cols].to_numpy(float)
    for g in np.unique(groups):
        te = groups == g; tr = ~te
        if len(np.unique(y[tr])) < 2:
            continue
        med = np.nanmedian(X[tr], 0); Xtr = np.where(np.isnan(X[tr]), med, X[tr]); Xte = np.where(np.isnan(X[te]), med, X[te])
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
        m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000).fit((Xtr - mu) / sd, y[tr])
        s[te] = m.decision_function((Xte - mu) / sd)
    ok = np.isfinite(s)
    return auc(s[ok & (y == 1)], s[ok & (y == 0)])


def combined(D, cols, rng):
    y = D.y.to_numpy(); groups = D.ep_any.to_numpy()
    x = loeo_auc(D, cols, y, groups)
    units = D.unit.to_numpy(); uu = np.unique(units)
    ulab = pd.Series(y, index=units).groupby(level=0).first().reindex(uu).to_numpy()
    null = []
    for _ in range(N_PERM_CLF):
        lab = dict(zip(uu, rng.permutation(ulab)))
        null.append(loeo_auc(D, cols, np.array([lab[u] for u in units]), groups))
    null = np.array(null)
    return dict(auc=round(x, 3), p=float((null >= x - 1e-12).mean()), null_95=round(float(np.percentile(null, 95)), 3), features=cols)


def main():
    rng = np.random.default_rng(SEED)
    T = json.load(open(os.path.join(P.W, "source_tests.json")))
    path_max = {f: max(abs(v) for v in T["path"][f].values() if v is not None) for f in FEATS}
    sets = dict(path_pass=[f for f in FEATS if path_max[f] < 0.2], all_ok=[f for f in FEATS if path_max[f] <= 0.3])
    Fr0 = pd.read_parquet(os.path.join(P.W, "ref_features.parquet")).drop(columns=["source"], errors="ignore")
    R = pd.read_csv(os.path.join(P.W, "refs_used.csv"))
    Fr0 = Fr0.merge(R[["id", "t0", "source"]], on="id")
    feats = FEATS + (["L_dur10_s"] if "L_dur10_s" in Fr0 else [])
    out = dict(sets=sets, path_max=path_max)
    for var, Fr in [("pairs", Fr0), ("pairs_no_nps", Fr0[Fr0.source != "NPS"])]:
      out[var] = {}
      print(f"\n===== {var}: {len(Fr)} references", flush=True)
      for name, (a, b) in PAIRS.items():
        D = Fr[Fr.cls.isin(a + b)].copy().reset_index(drop=True)
        D["y"] = D.cls.isin(a).astype(int)
        D["unit"] = [f"{c}_{e}" for c, e in zip(D.cls, np.zeros(len(D), int))]
        for c in D.cls.unique():
            m = D.cls == c
            D.loc[m, "unit"] = c + "_" + pd.Series(chain(D.t0[m].to_numpy(), EPISODE_D), index=D.index[m]).astype(str)
        D["ep_any"] = chain(D.t0.to_numpy(), EPISODE_D)
        res = {f: feature_test(D, f, rng) for f in feats}
        res = {f: v for f, v in res.items() if v}
        ph = holm({f: v["p"] for f, v in res.items()})
        for f in res:
            res[f]["p_holm"] = ph[f]
        comb = {k: combined(D, v, rng) for k, v in sets.items()}
        ep = D.groupby("cls").unit.nunique().to_dict()
        out[var][name] = dict(features=res, combined=comb, episodes=ep)
        print(f"\n{name}: episodes {ep}", flush=True)
        for f, v in sorted(res.items(), key=lambda kv: -abs(kv[1]["auc"] - 0.5)):
            print(f"  {f:15s} AUC {v['auc']:.2f} {v['ci']} p {v['p']:.4f} holm {v['p_holm']:.3f}", flush=True)
        for k, v in comb.items():
            print(f"  combined {k}: LOEO AUC {v['auc']} (null 95% {v['null_95']}, p {v['p']:.3f}) {v['features']}", flush=True)

    Fr = Fr0
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"))
    mo = pd.to_datetime(S.t0, utc=True, format="ISO8601").dt.month
    su_s, su_w = S[mo.isin([6, 7, 8, 9])], S[mo.isin([12, 1, 2, 3])]
    season = {}
    for f in feats:
        if f not in S:
            continue
        a, b = su_s[f].dropna().to_numpy(), su_w[f].dropna().to_numpy()
        ra, rb = rng.choice(a, min(len(a), 4000), replace=False), rng.choice(b, min(len(b), 4000), replace=False)
        season[f] = round(auc(ra, rb), 3)
    out["season_auc_summer_vs_winter"] = season
    print("\nsample su, AUC summer vs winter:", season, flush=True)
    json.dump(out, open(os.path.join(P.W, "source_tests_honest.json"), "w"), indent=1)
    print("TESTS_DONE")


if __name__ == "__main__":
    main()
