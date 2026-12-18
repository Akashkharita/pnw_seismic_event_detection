"""Do discrete su source types appear when only the best-recorded events are clustered? (2 Dec 2026)
cluster_validity.py (30 Nov) found one continuous axis (impulsive -> slow build-up) and no discrete types on the whole
sample (34,231 su, snr3 >= 18 dB). Large mass movements in the literature (Allstadt et al. 2018) are distinct; the sample
is mostly small events, where the distinguishing shape may be lost. Here the same tests run on top-quality tiers.

  tiers     all      the sample (reference, as 30 Nov)
            top      8 feature stations, snr3 >= SNR_TOP, M >= 0.5, located (loc_ok)
            top_M1   >= 6 feature stations, snr3 >= SNR_TOP, M >= 1
  sets      source8   the 8 path/site-corrected source features of 30 Nov (source_tests_honest all_ok, no impacts)
            allstadt  shape features named in the mass-movement literature: source duration, rise time near, rise
                      fraction, envelope kurtosis and crest factor (impulsiveness), frequency glide (fi change,
                      late/early centroid ratio), high/low-band duration ratio, spectral slopes, moving centroid
            allstadt_resid  the same, each residualised (OLS, within the tier) on M, nearest and mean station distance:
                      size and distance removed
  tests     discrete   cluster_validity.metrics (gap statistic, GMM BIC, Ward, HDBSCAN, k = 4 ARI / silhouette, GMM
                       certainty) against a Gaussian with the same covariance
            power      the same metrics on the 30 Nov synthetic two-type and continuum events, subsampled to the size of
                       each tier: could a tier this small show two types at all?
            repeat     station-half repeatability (odd vs even ranked stations, validity/subset_*.parquet): Spearman
                       per source feature in each tier; noisy measurements blur types into a cloud
            external   KMeans k = 2, 3 on each tier: per cluster infrasound fire share among sensitive events (sens >= 0.5,
                       2020+) with a logistic adjustment for sens, distance, elevation, M; REDPy repeater share (2019+);
                       for source8 also the reference events (rockfall, snow avalanche, ice fall, debris flow, icequake,
                       summit LF) placed in the fitted clusters
  PS_OUT=/data/wsd01/ak287/source/epoch OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/source/top_tier_clusters.py
Out: /data/wsd01/ak287/source/epoch/top_tier/result.json
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import cluster_validity as CV                                  # noqa: E402

W = CV.P.W
O = os.path.join(W, "top_tier")
IS = "/data/wsd01/ak287/subtype/infra_scan"
SNR_TOP, SEED = 25.0, 0
SOURCE8 = CV.cols()
ALLSTADT = ["dur0_24", "rise_near", "L_rise_frac", "env_kurtosis", "crest_factor", "L_fi_change", "centroid_ratio_late_early",
            "L_dur_hi_over_lo", "src_24_12", "src_48_24", "M_centroid_shift_km"]
NUIS = ["M", "near_R", "mean_R"]


def data():
    S = pd.read_parquet(os.path.join(W, "source_features.parquet"))
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "M", "loc_ok", "d_summit_km", "surf_elev_km"])
    F = pd.read_csv("/data/wsd01/ak287/cluster_v3/features.csv", usecols=["id"] + [c for c in ALLSTADT if c not in S.columns])
    E = pd.read_parquet(os.path.join(IS, "direct", "events.parquet"), columns=["id", "fire", "sens"])
    R = pd.read_parquet(os.path.join(IS, "redpy", "matches.parquet"), columns=["id", "match"])
    D = S.merge(C, on="id", how="left").merge(F, on="id", how="left").merge(E, on="id", how="left").merge(R, on="id", how="left")
    rng = np.random.default_rng(SEED)
    D["rise_near"] = D.rise_near + rng.uniform(-0.5, 0.5, len(D))            # integer seconds: de-quantise
    tiers = dict(all=np.ones(len(D), bool),
                 top=((D.n_sta >= 8) & (D.snr3 >= SNR_TOP) & (D.M >= 0.5) & D.loc_ok.fillna(False)).to_numpy(),
                 top_M1=((D.n_sta >= 6) & (D.snr3 >= SNR_TOP) & (D.M >= 1.0)).to_numpy())
    return D, tiers


def resid(T, c):
    X = T[c].copy()
    Z = np.column_stack([np.ones(len(T))] + [T[n].fillna(T[n].median()).to_numpy() for n in NUIS])
    for k in c:
        y = X[k].to_numpy(float); ok = np.isfinite(y)
        b = np.linalg.lstsq(Z[ok], y[ok], rcond=None)[0]; X.loc[ok, k] = y[ok] - Z[ok] @ b
    return X


def feats(T, name):
    if name == "source8":
        return T[SOURCE8]
    if name == "allstadt":
        return T[ALLSTADT]
    return resid(T, ALLSTADT)


def external(T, X, k, refs=None):
    lab = KMeans(k, n_init=10, random_state=SEED).fit(X)
    T = T.assign(cl=lab.labels_)
    out = {}
    for c, g in T.groupby("cl"):
        s = g[g.sens >= 0.5]; r = g[g.match.notna()]
        out[int(c)] = dict(n=len(g), M_med=round(float(g.M.median()), 2), rise_med=round(float(g.rise_near.median()), 1),
                           dur_med=round(float(g.dur0_24.median()), 1),
                           fire_sens=round(float(s.fire.mean()), 3) if len(s) else None, n_sens=len(s),
                           redpy=round(float(r.match.mean()), 3) if len(r) else None, n_redpy=len(r))
    s = T[(T.sens >= 0.5) & T.fire.notna()].copy()
    if len(s) > 50 and s.fire.sum() >= 10:
        Z = pd.get_dummies(s.cl, prefix="c", drop_first=True).astype(float)
        base = s[["sens", "d_summit_km", "surf_elev_km", "M"]].fillna(s[["sens", "d_summit_km", "surf_elev_km", "M"]].median())
        Zb = (base - base.mean()) / base.std()
        m = LogisticRegression(C=10, max_iter=2000).fit(pd.concat([Zb, Z], axis=1), s.fire > 0)
        out["fire_logit_cluster_coef"] = dict(zip(Z.columns, np.round(m.coef_[0][-Z.shape[1]:], 3).tolist()))
    if refs is not None:
        rl = lab.predict(refs[1])
        out["refs"] = pd.crosstab(refs[0].cls, rl).to_dict("index")
    return out


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    D, tiers = data()
    Fr = pd.read_parquet(os.path.join(W, "ref_features.parquet"))
    Fr["rise_near"] = Fr.rise_near + rng.uniform(-0.5, 0.5, len(Fr))
    syn = {n: pd.read_parquet(os.path.join(CV.O, f"synth_{n}.parquet")) for n in ["two_types", "continuum"]}
    halves = {h: pd.read_parquet(os.path.join(CV.O, f"subset_{h}.parquet")).set_index("id") for h in ["odd", "even"]}
    res = {}
    for t, m in tiers.items():
        T = D[m].reset_index(drop=True); r = dict(n=len(T), n_sens=int((T.sens >= 0.5).sum()), n_fire=int((T.fire > 0).sum()),
                                                  n_redpy=int(T.match.notna().sum()), M_med=round(float(T.M.median()), 2))
        print(f"\n=== tier {t}: {r}", flush=True)
        # repeatability across station halves
        ids = T.id[T.id.isin(halves["odd"].index) & T.id.isin(halves["even"].index)]
        r["repeat_spearman"] = {c: round(float(spearmanr(halves["odd"].loc[ids, c], halves["even"].loc[ids, c], nan_policy="omit")[0]), 2)
                                for c in SOURCE8} if len(ids) > 50 else None
        r["repeat_n"] = int(len(ids))
        print("repeat", r["repeat_spearman"], flush=True)
        for s in ["source8", "allstadt", "allstadt_resid"]:
            X, qt = CV.qmap(feats(T, s), list(feats(T, s).columns))
            r[s] = dict(discrete=CV.metrics(X, rng, f"{t}/{s}"))
            refs = (Fr, CV.qmap(Fr, SOURCE8, qt)[0]) if s == "source8" else None
            r[s]["external"] = {k: external(T, X, k, refs) for k in [2, 3]}
            print("external", json.dumps(r[s]["external"], default=str)[:1500], flush=True)
        if t != "all":                                         # power at this tier size
            r["power"] = {}
            for n, Sy in syn.items():
                Sy = Sy.copy(); Sy["rise_near"] = Sy.rise_near + rng.uniform(-0.5, 0.5, len(Sy))
                Sy = Sy.sample(min(len(T), len(Sy)), random_state=SEED)
                r["power"][n] = CV.metrics(CV.qmap(Sy, SOURCE8)[0], rng, f"power {t} synth {n}")
        res[t] = r
        json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
