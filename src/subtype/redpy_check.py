"""Are the su that score below even the "silent" class (acoustic_score) REDPy repeaters, i.e. the repeating summit
icequakes of Allstadt & Malone (2014)? PNSN REDPy (data/redpy_rainier, family + time, Jan 2019 onward), so only
2019-2025 can be tested; the 2011-12 swarms cannot.

  match    an su matches when a REDPy time lies within [LAG_LO, LAG_HI] s of its v3 onset (the offset histogram peaks
           there; REDPy times are trigger/peak times). Chance rate: the same test with the onset shifted by SHIFTS s
           (mean over shifts), per group; excess = raw - chance
  groups   acoustic score band (below m0, m0-m1, above m1; and quintiles), k = 4 cluster, infrasound label (heard /
           silent), calendar month, fall_score band; all 2019-2025 clustering-sample su, and the acoustic domain
           (<= 10 km, M >= 0) separately
  families per group: matched families, share of matches in the largest family (one swarm or many?)
  95% CI: day-block bootstrap of the excess
  ~/miniconda3/envs/surface/bin/python src/subtype/redpy_check.py
Out: /data/wsd01/ak287/subtype/infra_scan/redpy/ (matches.parquet, result.json)
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infra_scan as IS                                        # noqa: E402

REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
REDPY = os.path.join(REPO, "data", "redpy_rainier", "catalog_pnsn_2026-11-04.txt")
W = "/data/wsd01/ak287/source/epoch"
O = os.path.join(IS.D, "redpy")
LAG_LO, LAG_HI, NB, SEED, TZ = -5.0, 15.0, 200, 0, "America/Los_Angeles"
SHIFTS = np.r_[-2000:-199:150, 200:2001:150].astype(float)    # s, away from the event and its coda


def nearest(r, t):
    """Index of the REDPy time nearest each t, and the offset r - t."""
    i = np.clip(np.searchsorted(r, t), 1, len(r) - 1)
    j = np.where(np.abs(r[i - 1] - t) <= np.abs(r[i] - t), i - 1, i)
    return j, r[j] - t


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    R = pd.read_csv(REDPY, sep="\t"); R.columns = ["family", "t"]
    R["ts"] = pd.to_datetime(R.t, utc=True, format="ISO8601").values.astype("datetime64[ms]").astype(np.int64) / 1e3
    R = R.sort_values("ts").reset_index(drop=True); r = R.ts.to_numpy()

    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"))
    A = pd.read_parquet(os.path.join(IS.D, "acoustic", "scores.parquet"), columns=["id", "score"])
    res_a = json.load(open(os.path.join(IS.D, "acoustic", "result.json"))); m1, m0 = res_a["m1"], res_a["m0"]
    Lb = pd.read_parquet(os.path.join(IS.D, "labels", "labels.parquet"), columns=["id", "y"])
    D = C[C.fall_score.notna() & (C.t >= pd.Timestamp("2019-01-01", tz="UTC")) & (C.t < pd.Timestamp(R.t.max(), tz="UTC"))]
    D = D.merge(A, on="id").merge(Lb, on="id", how="left").reset_index(drop=True)
    t = D.t.values.astype("datetime64[ms]").astype(np.int64) / 1e3
    j, off = nearest(r, t)
    D["match"] = (off >= LAG_LO) & (off <= LAG_HI); D["family"] = np.where(D.match, R.family.to_numpy()[j], -1)
    chance = np.mean([(lambda o: (o >= LAG_LO) & (o <= LAG_HI))(nearest(r, t + s)[1]) for s in SHIFTS], 0)
    D["chance"] = chance
    lt = D.t.dt.tz_convert(TZ); D["month"] = lt.dt.month; D["day"] = lt.dt.floor("D")
    D["score_band"] = np.select([D.score < m0, D.score > m1], ["below silent mean", "above heard mean"], "between")
    D["score_q"] = pd.qcut(D.score, 5, labels=["q1 (low)", "q2", "q3", "q4", "q5 (high)"]).astype(str)
    D["cluster"] = D.src_cluster.astype("Int64").astype(str)
    D["label"] = D.y.map({1.0: "heard", 0.0: "silent"}).fillna("unlabelled")
    D["fall_band"] = np.select([D.fall_score < 0.3, D.fall_score > 0.7], ["<0.3", ">0.7"], "0.3-0.7")
    D["domain"] = (D.d_summit_km <= 10) & (D.M >= 0)
    D[["id", "t", "score", "match", "family", "chance"]].to_parquet(os.path.join(O, "matches.parquet"), index=False)

    dcode, dn = pd.factorize(D.day)
    boots = [np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode].astype(float) for _ in range(NB)]

    def table(X, col):
        out = {}
        bx = [b[X.index] for b in boots]
        for g in sorted(X[col].unique()):
            m = (X[col] == g).to_numpy(); Y = X[m]
            ex = Y.match.mean() - Y.chance.mean()
            bb = [np.average(Y.match - Y.chance, weights=w[m]) if w[m].sum() else np.nan for w in bx]
            fam = Y.family[Y.match].value_counts()
            out[str(g)] = dict(n=int(m.sum()), raw=round(float(Y.match.mean()), 4), chance=round(float(Y.chance.mean()), 4),
                               excess=round(float(ex), 4), ci=np.round(np.nanpercentile(bb, [2.5, 97.5]), 4).tolist(),
                               families=int(len(fam)), top_family_share=round(float(fam.iloc[0] / fam.sum()), 3) if len(fam) else None)
        return out

    res = dict(n=len(D), redpy_events=len(R), lag=[LAG_LO, LAG_HI],
               overall=dict(raw=round(float(D.match.mean()), 4), chance=round(float(D.chance.mean()), 4)))
    for scope, X in [("all", D), ("domain", D[D.domain])]:
        res[scope] = {}
        for col in ["score_band", "score_q", "cluster", "label", "month", "fall_band"]:
            res[scope][col] = table(X, col)
            print(scope, col, {k: (v["n"], v["excess"], v["ci"], v["families"], v["top_family_share"]) for k, v in res[scope][col].items()}, flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("overall", res["overall"]); print("ALL_DONE")


if __name__ == "__main__":
    main()
