"""Tier A/B su heard on infrasound: how many, and which reference group do they resemble seismically? (7 Dec 2026)

Population: the physics_catalog sample (tier A/B, 8-station clustering windows, >= 3 stations SNR >= 15), 2020 onward
(infrasound era), joined to the direct infrasound scan (fire = arrival at the expected time on the peak rule; sens =
probability that the arrays would catch a real acoustic source at that time).
  rates      heard share (Wilson 95% CI) for all, sens >= 0.5, and by magnitude; reference rule rates from qs_check
  similar    each su assigned to the closest reference group (fall = rock + ice fall, snow avalanche, icequake,
             summit LF), two ways, each on two feature sets (timing only: log 2-4 Hz duration, log energy duration,
             log rise time; all 7 corrected features):
               centroid  Mahalanobis distance to the group mean with the pooled within-group covariance, equal priors
               knn       mean distance to the 3 nearest references of each group (standardised), smallest wins
             shares for heard vs not heard (sens >= 0.5), also with not-heard reweighted to the heard M distribution;
             held-out accuracy of each assigner on the references themselves (leave-one-out)
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/heard_similarity.py
Out: W/audit/heard_similarity/result.json
"""
import os, json, warnings
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/heard_similarity"
FE = ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "hf_48_24_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
DUR = FE[:3]; SETS = {"timing": DUR, "all7": FE}
GROUPS = {"fall": ["rockfall", "ice fall"], "snow avalanche": ["snow avalanche"], "icequake": ["icequake"], "summit LF": ["summit LF"]}


def wilson(k, n, z=1.96):
    if n == 0:
        return [np.nan, np.nan]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 3), round(c + h, 3)]


def prep(D, cols, mu=None, sd=None):
    X = D[cols].copy()
    for c in [c for c in cols if c in DUR]:
        X[c] = np.log10(X[c].clip(lower=0.5))
    X = X.values
    if mu is None:
        mu, sd = X.mean(0), X.std(0)
    return (X - mu) / sd, mu, sd


def centroid_fit(X, y):
    labs = sorted(set(y)); M = {g: X[y == g].mean(0) for g in labs}
    Sw = sum(np.cov(X[y == g].T) * (np.sum(y == g) - 1) for g in labs) / (len(y) - len(labs))
    Si = np.linalg.pinv(np.atleast_2d(Sw)); return labs, M, Si


def centroid_pred(model, X):
    labs, M, Si = model; d = np.column_stack([np.einsum("ij,jk,ik->i", X - M[g], Si, X - M[g]) for g in labs])
    return np.array(labs)[d.argmin(1)]


def knn_pred(Xr, yr, X, k=3):
    labs = sorted(set(yr)); d = []
    for g in labs:
        G = Xr[yr == g]; D2 = ((X[:, None, :] - G[None, :, :]) ** 2).sum(-1); d.append(np.sort(D2, 1)[:, :k].mean(1))
    return np.array(labs)[np.argmin(np.column_stack(d), 1)]


def main():
    os.makedirs(O, exist_ok=True)
    V = pd.read_parquet(f"{W}/physics_catalog/events.parquet").dropna(subset=FE)
    A = V[(V.year >= 2020)]; I = A.dropna(subset=["fire"]); H = I[I.sens >= 0.5]
    res = dict(n_tierAB_sample_all=int(len(V)), n_2020plus=int(len(A)), n_with_infrasound=int(len(I)), n_sens_ge_0p5=int(len(H)))
    res["heard_all"] = dict(k=int(I.fire.sum()), n=int(len(I)), rate=round(float(I.fire.mean()), 3), ci=wilson(int(I.fire.sum()), len(I)))
    res["heard_sens05"] = dict(k=int(H.fire.sum()), n=int(len(H)), rate=round(float(H.fire.mean()), 3), ci=wilson(int(H.fire.sum()), len(H)))
    H = H.assign(Mb=pd.cut(H.M, [-2, 0, 0.5, 1, 3], labels=["<0", "0-0.5", "0.5-1", ">=1"]))
    res["heard_by_M"] = {str(b): dict(n=int(len(d)), rate=round(float(d.fire.mean()), 3), ci=wilson(int(d.fire.sum()), len(d))) for b, d in H.groupby("Mb")}
    res["refs_rule"] = {k: {kk: v[kk] for kk in ("n", "fire", "n_fire")} for k, v in json.load(open("/data/wsd01/ak287/subtype/infra_scan/qs_check/result.json"))["refs_rule"].items()}
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet"); R = R[R.group.isin(sum(GROUPS.values(), []))].dropna(subset=FE)
    R["g"] = R.group.map({m: g for g, ms in GROUPS.items() for m in ms}); yr = R.g.values
    w = H.fire == 1; wq = H[~w].Mb.value_counts(normalize=True); wh = H[w].Mb.value_counts(normalize=True)
    wt = H[~w].Mb.map(wh / wq).astype(float).values
    res["similar"] = {}
    for sname, cols in SETS.items():
        Xr, mu, sd = prep(R, cols); Xs, _, _ = prep(H, cols, mu, sd)
        model = centroid_fit(Xr, yr); loo_c, loo_k = [], []
        for i in range(len(Xr)):
            m = np.ones(len(Xr), bool); m[i] = False
            loo_c.append(centroid_pred(centroid_fit(Xr[m], yr[m]), Xr[i:i + 1])[0]); loo_k.append(knn_pred(Xr[m], yr[m], Xr[i:i + 1])[0])
        loo = {}
        for nm, p in (("centroid", np.array(loo_c)), ("knn", np.array(loo_k))):
            loo[nm] = {g: round(float((p[yr == g] == g).mean()), 3) for g in GROUPS}
            loo[nm]["balanced"] = round(float(np.mean(list(loo[nm].values()))), 3)
        out = dict(loo_recall_on_refs=loo)
        for nm, pred in (("centroid", centroid_pred(model, Xs)), ("knn", knn_pred(Xr, yr, Xs))):
            P = pd.Series(pred, index=H.index)
            out[nm] = dict(heard=P[w].value_counts(normalize=True).round(3).to_dict(), not_heard=P[~w].value_counts(normalize=True).round(3).to_dict(),
                           not_heard_M_matched={g: round(float(np.sum(wt * (P[~w].values == g)) / np.sum(wt)), 3) for g in GROUPS},
                           heard_rate_by_assigned={g: dict(n=int((P == g).sum()), rate=round(float(H.fire[P == g].mean()), 3) if (P == g).any() else None,
                                                           ci=wilson(int(H.fire[P == g].sum()), int((P == g).sum()))) for g in GROUPS})
        res["similar"][sname] = out
        print(sname, json.dumps(out), flush=True)
    med = pd.concat([H.assign(g=np.where(w, "su heard", "su not heard")), R.assign(g=R.g)])
    res["medians"] = med.groupby("g")[DUR + ["hf_816_24_r", "evo_816_24_r"]].median().round(2).to_dict(orient="index")
    res["M_median"] = dict(heard=round(float(H[w].M.median()), 2), not_heard=round(float(H[~w].M.median()), 2))
    for k in ("n_tierAB_sample_all", "n_2020plus", "n_with_infrasound", "n_sens_ge_0p5", "heard_all", "heard_sens05", "heard_by_M", "medians", "M_median"):
        print(k, json.dumps(res[k]), flush=True)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
