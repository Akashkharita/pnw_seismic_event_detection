"""Is the fall-vs-flow (rock fall vs avalanche) separation real, or season? (7 Dec 2026)

Audit C91: 14/15 snow avalanches are Nov-Apr and 11/14 rock falls are May-Oct, and a winter flag alone gives AUC 0.73.
Tests on the physics_lab references (station-corrected features *_r):
  control    does season change the features of events whose type does not change with season? winter - summer median
             per feature for point sources (icequake + summit LF) and for the 765 ref-matched su, bootstrap 95% CI,
             next to the fall - flow difference within summer
  within     fall (rock fall + ice fall) vs flow (snow avalanche + debris flow + Nisqually 2011) inside one season:
             single-feature AUC with episode-bootstrap CI; 7-feature logistic, leave-one-episode-out (episode = group + day;
             Nisqually 2011 also as one episode); summer and winter separately
  stratified pooled over seasons: labels permuted only within season (and within season x label source), AUC averaged
             over strata -> p of the feature beyond season
  sensitivity  without uncertain labels ('?' in the flow-log note), without Nisqually 2011, without debris flows,
             summer leave-one-source-out (ESEC / NPS / flow log)
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/season_deconfound.py
Out: W/audit/season/{refs.csv, result.json}
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
warnings.filterwarnings("ignore")
W = P.W; O = os.path.join(W, "audit", "season"); LAB = os.path.join(W, "physics_lab")
FE = ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "hf_48_24_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
FALL, FLOW = ["rockfall", "ice fall"], ["snow avalanche", "debris flow", "Nisqually 2011"]
NB, NP = 2000, 5000


def load():
    R = pd.read_parquet(os.path.join(LAB, "events.parquet"))
    E = pd.read_csv(os.path.join(W, "env_store", "events.csv"), usecols=["id", "t0", "source"])
    U = pd.read_csv(os.path.join(W, "ref_matched", "refs.csv"), usecols=["id", "uncertain"])
    R = R.merge(E, on="id", how="left").merge(U, on="id", how="left")
    t = pd.to_datetime(R.t0, utc=True, format="ISO8601"); R["month"] = t.dt.month; R["winter"] = R.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
    R["day"] = t.dt.strftime("%Y-%m-%d"); R["episode"] = R.group + "|" + R.day
    R["uncertain"] = R.uncertain.fillna(False).astype(bool)
    return R


def auc(y, s):
    return float(roc_auc_score(y, s)) if len(np.unique(y)) == 2 else np.nan


def boot_auc(D, f, rng):
    """Single-feature AUC (flow = 1, higher feature -> flow) with an episode bootstrap 95% CI."""
    y = D.flow.values; a = auc(y, D[f].values); eps = D.episode.unique(); idx = {e: np.where(D.episode.values == e)[0] for e in eps}; b = []
    for _ in range(NB):
        j = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))]); v = auc(y[j], D[f].values[j])
        if np.isfinite(v):
            b.append(v)
    return [round(a, 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)]


def logo(D, cols, groups):
    mk = lambda: make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))
    y = D.flow.values; s = np.full(len(D), np.nan); g = groups.values
    for k in np.unique(g):
        m = g == k
        if len(np.unique(y[~m])) == 2:
            s[m] = mk().fit(D.loc[~m, cols].values, y[~m]).predict_proba(D.loc[m, cols].values)[:, 1]
    ok = np.isfinite(s); return round(auc(y[ok], s[ok]), 3), int(ok.sum())


def strat_perm(D, f, strata, rng):
    """AUC averaged over strata (weights = n_pos * n_neg) and its p with labels shuffled inside each stratum."""
    def stat(y):
        num = den = 0.0
        for k, ix in groups.items():
            yy = y[ix]; npos = yy.sum(); nneg = len(yy) - npos
            if npos and nneg:
                w = npos * nneg; num += w * roc_auc_score(yy, x[ix]); den += w
        return num / den if den else np.nan
    x = D[f].values; y = D.flow.values; groups = {k: np.where(strata.values == k)[0] for k in strata.unique()}
    obs = stat(y); null = []
    for _ in range(NP):
        yp = y.copy()
        for ix in groups.values():
            yp[ix] = rng.permutation(yp[ix])
        null.append(stat(yp))
    null = np.array(null); p = float((np.abs(null - 0.5) >= abs(obs - 0.5)).mean())
    return round(float(obs), 3), round(p, 4)


def control(R, rng):
    out = {}
    for nm, sel in (("point sources", R.group.isin(["icequake", "summit LF"])), ("su (765)", R.group == "su")):
        D = R[sel]; out[nm] = {}
        for f in FE:
            w, s = D.loc[D.winter == 1, f].dropna().values, D.loc[D.winter == 0, f].dropna().values
            b = [np.median(rng.choice(w, len(w))) - np.median(rng.choice(s, len(s))) for _ in range(NB)]
            out[nm][f] = [round(float(np.median(w) - np.median(s)), 2), round(float(np.percentile(b, 2.5)), 2), round(float(np.percentile(b, 97.5)), 2), len(w), len(s)]
    S = R[R.group.isin(FALL + FLOW) & (R.winter == 0)]
    out["summer flow - fall"] = {f: round(float(S.loc[S.group.isin(FLOW), f].median() - S.loc[S.group.isin(FALL), f].median()), 2) for f in FE}
    W_ = R[R.group.isin(FALL + FLOW) & (R.winter == 1)]
    out["winter flow - fall"] = {f: round(float(W_.loc[W_.group.isin(FLOW), f].median() - W_.loc[W_.group.isin(FALL), f].median()), 2) for f in FE}
    return out


def within(M, rng, tag):
    res = {}
    for season, D in (("summer", M[M.winter == 0]), ("winter", M[M.winter == 1])):
        D = D.reset_index(drop=True); r = dict(n_fall=int((D.flow == 0).sum()), n_flow=int((D.flow == 1).sum()),
                                               groups=D.groupby(["group", "source"]).size().to_dict())
        r["single"] = {f: boot_auc(D, f, rng) for f in FE}
        r["logo_7feat"] = logo(D, FE, D.episode)
        r["logo_dur_e"] = logo(D, ["dur_e_bb_r"], D.episode)
        nq = D.episode.where(D.group != "Nisqually 2011", "Nisqually 2011")
        r["logo_7feat_nisq1"] = logo(D, FE, nq)
        res[season] = {k: (v if not isinstance(v, dict) else {str(a): b for a, b in v.items()}) for k, v in r.items()}
        print(tag, season, r["n_fall"], r["n_flow"], "dur_e", r["single"]["dur_e_bb_r"], "rise", r["single"]["rise_bb_r"], "evo", r["single"]["evo_816_24_r"],
              "logo7", r["logo_7feat"], "logo_dur", r["logo_dur_e"], flush=True)
    res["stratified_season"] = {f: strat_perm(M, f, M.winter.astype(str), rng) for f in FE}
    res["stratified_season_source"] = {f: strat_perm(M, f, M.winter.astype(str) + "|" + M.source, rng) for f in ["dur_e_bb_r", "dur_q_24_r", "rise_bb_r", "evo_816_24_r"]}
    res["winter_flag_auc_pooled"] = round(auc(M.flow.values, M.winter.values), 3)
    print(tag, "stratified (season)", res["stratified_season"], flush=True)
    print(tag, "stratified (season x source)", res["stratified_season_source"], flush=True)
    return res


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(0)
    R = load(); M = R[R.group.isin(FALL + FLOW)].copy(); M["flow"] = M.group.isin(FLOW).astype(int)
    M[["id", "group", "source", "t0", "month", "winter", "uncertain", "episode"] + FE].to_csv(os.path.join(O, "refs.csv"), index=False)
    res = dict(table=pd.crosstab([M.group, M.source], M.winter).rename(columns={0: "summer", 1: "winter"}).reset_index().to_dict(orient="records"))
    res["control"] = control(R, rng)
    for k, v in res["control"].items():
        print("control", k, json.dumps(v), flush=True)
    res["main"] = within(M, rng, "main")
    res["no_uncertain"] = within(M[~M.uncertain].copy(), rng, "no_uncertain")
    res["no_nisqually"] = within(M[M.group != "Nisqually 2011"].copy(), rng, "no_nisqually")
    res["no_debris"] = within(M[M.group != "debris flow"].copy(), rng, "no_debris")
    S = M[M.winter == 0].reset_index(drop=True); res["summer_leave_source_out"] = {}
    for src in S.source.unique():
        tr, te = S[S.source != src], S[S.source == src]
        if te.flow.nunique() < 2 or tr.flow.nunique() < 2:
            res["summer_leave_source_out"][src] = dict(n=len(te), note="one class only in test source"); continue
        mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)).fit(tr[FE].values, tr.flow.values)
        res["summer_leave_source_out"][src] = dict(n=len(te), auc_7feat=round(auc(te.flow.values, mdl.predict_proba(te[FE].values)[:, 1]), 3),
                                                   auc_dur_e=round(auc(te.flow.values, te.dur_e_bb_r.values), 3))
    print("summer leave-source-out", res["summer_leave_source_out"], flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    print("SEASON_DONE", flush=True)


if __name__ == "__main__":
    main()
