"""Audit of the 'one cloud' claim (7 Dec 2026): are the catalog su discrete in the physics features?

physics_catalog.py tested discreteness once (cluster_validity.metrics on z-scored features, durations in raw seconds,
Gaussian null with the same covariance, Tibshirani first-k rule) and got k = 1; log durations gave k = 3. Here a grid:
  scalings   raw_z | log_z (log10 durations) | rank_normal (each feature -> normal scores) | log_robust (median / IQR)
  features   all7 | one4 (one per physical direction: log energy duration, 8-16/2-4, 1-2/2-4, HF change after peak)
             | white7 (all 7 whitened by PCA: each independent direction weighted once)
  nulls      gauss  (Gaussian, same mean and covariance)
             copula (Gaussian copula with the empirical marginals: keeps skew and rank correlation, no lumps)
  metrics    whole gap curve k = 1..8 (KMeans, 10 null draws), k by the first-k rule and by the global maximum,
             silhouette at k = 2..4 vs null, valley depth between k = 3 centroids vs null, HDBSCAN (min cluster 100 / 300), KDE mode count on PC1-3
  regions    KMeans k = 3 on log_z all7: medians, size, reference groups (physics_lab events) placed in the regions,
             heard-on-infrasound rate (2020+, sens >= 0.5), M, and repeatability of the region from odd vs even stations
3 random subsamples of 6,000 su per cell.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/continuum_grid.py
Out: W/audit/continuum/{grid.csv, regions.json}
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from scipy.stats import norm, rankdata, gaussian_kde
from sklearn.cluster import KMeans, HDBSCAN
from sklearn.metrics import silhouette_score, adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
warnings.filterwarnings("ignore")
W = P.W; O = os.path.join(W, "audit", "continuum"); CAT = os.path.join(W, "physics_catalog"); LAB = os.path.join(W, "physics_lab")
FE = ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "hf_48_24_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
DUR = FE[:3]; ONE4 = ["dur_e_bb_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
NSUB, KMAX, B = 6000, 8, 10


def transform(D, how, ref=None):
    """Scale D (DataFrame); ref = the catalog frame the scaling is fitted on (default D)."""
    ref = D if ref is None else ref; X, R = D.copy(), ref.copy()
    if how != "raw_z":
        for c in [c for c in DUR if c in X]:
            X[c] = np.log10(X[c].clip(lower=0.5)); R[c] = np.log10(R[c].clip(lower=0.5))
    if how in ("raw_z", "log_z"):
        return ((X - R.mean()) / R.std()).values
    if how == "log_robust":
        q = R.quantile([0.25, 0.5, 0.75]); return ((X - q.loc[0.5]) / (q.loc[0.75] - q.loc[0.25])).values
    if how == "rank_normal":
        return np.column_stack([norm.ppf(np.clip(np.searchsorted(np.sort(R[c].values), X[c].values, side="right") / (len(R) + 1), 1e-4, 1 - 1e-4)) for c in X])
    raise ValueError(how)


def whiten(Z):
    mu = Z.mean(0); U, s, Vt = np.linalg.svd(Z - mu, full_matrices=False); return (Z - mu) @ Vt.T / (s / np.sqrt(len(Z)))


def nulls(Z, kind, rng):
    if kind == "gauss":
        mu, C = Z.mean(0), np.cov(Z.T); return lambda: rng.multivariate_normal(mu, C, len(Z))
    S = np.sort(Z, 0); Q = np.column_stack([norm.ppf(rankdata(Z[:, j]) / (len(Z) + 1)) for j in range(Z.shape[1])]); Cq = np.corrcoef(Q.T)

    def draw():
        G = rng.multivariate_normal(np.zeros(Z.shape[1]), Cq, len(Z)); U = norm.cdf(G)
        return np.column_stack([S[np.minimum((U[:, j] * len(Z)).astype(int), len(Z) - 1), j] for j in range(Z.shape[1])])
    return draw


def logw(Z, k):
    return np.log(KMeans(k, n_init=4, random_state=0).fit(Z).inertia_) if k > 1 else np.log(((Z - Z.mean(0)) ** 2).sum())


def modes(x):
    g = np.linspace(*np.percentile(x, [0.5, 99.5]), 400); d = gaussian_kde(x)(g)
    return int(((d[1:-1] > d[:-2]) & (d[1:-1] > d[2:]) & (d[1:-1] > 0.05 * d.max())).sum())


def valley(Z, k=3):
    """Min over centroid pairs of (lowest KDE density between the two centroids) / (lower density at the centroids),
    on the 1-D projection of the pair's points onto the line joining the centroids. ~1 = no valley, << 1 = a gap."""
    km = KMeans(k, n_init=4, random_state=0).fit(Z); lab, C = km.labels_, km.cluster_centers_; out = []
    for i in range(k):
        for j in range(i + 1, k):
            m = (lab == i) | (lab == j); d = C[j] - C[i]; t = (Z[m] - C[i]) @ d / (d @ d)
            g = np.linspace(0, 1, 101); f = gaussian_kde(t)(g); out.append(float(f[20:81].min() / min(f[0], f[-1])))
    return round(min(out), 3)


def cell(Z, null_kind, rng):
    Nd = nulls(Z, null_kind, rng); N = [Nd() for _ in range(B)]
    gap, sd = [], []
    for k in range(1, KMAX + 1):
        ln = np.array([logw(z, k) for z in N]); gap.append(float(ln.mean() - logw(Z, k))); sd.append(float(ln.std() * np.sqrt(1 + 1 / B)))
    k_first = next((k for k in range(1, KMAX) if gap[k - 1] >= gap[k] - sd[k]), KMAX)
    out = dict(gap=[round(g, 4) for g in gap], gap_sd=[round(s, 4) for s in sd], k_first=k_first, k_max=int(np.argmax(gap) + 1))
    for k in (2, 3, 4):
        lab = KMeans(k, n_init=4, random_state=0).fit_predict(Z); ln = KMeans(k, n_init=4, random_state=0).fit_predict(N[0])
        out[f"sil{k}"] = round(float(silhouette_score(Z, lab, sample_size=3000, random_state=0)), 3)
        out[f"sil{k}_null"] = round(float(silhouette_score(N[0], ln, sample_size=3000, random_state=0)), 3)
    for m in (100, 300):
        out[f"hdb{m}"] = int(HDBSCAN(min_cluster_size=m).fit(Z).labels_.max() + 1)
    out["valley3"], out["valley3_null"] = valley(Z), valley(N[0])
    U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False)
    out["modes_pc123"] = [modes((Z - Z.mean(0)) @ Vt[i]) for i in range(3)]
    return out


def grid(V):
    rows = []
    for how in ("raw_z", "log_z", "rank_normal", "log_robust"):
        for fs in ("all7", "one4", "white7"):
            cols = ONE4 if fs == "one4" else FE; Zall = transform(V[cols], how)
            if fs == "white7":
                Zall = whiten(Zall)
            for rep in range(3):
                rng = np.random.default_rng(rep); Z = Zall[rng.choice(len(Zall), NSUB, replace=False)]
                for nk in ("gauss", "copula"):
                    r = cell(Z, nk, np.random.default_rng(100 + rep)); r.update(scaling=how, features=fs, rep=rep, null=nk); rows.append(r)
                    print(how, fs, rep, nk, "k_first", r["k_first"], "k_max", r["k_max"], "gap", r["gap"][:5], "sil3", r["sil3"], r["sil3_null"],
                          "valley", r["valley3"], r["valley3_null"], "hdb", r["hdb100"], "modes", r["modes_pc123"], flush=True)
    return pd.DataFrame(rows)


def regions(V):
    import physics_catalog as PC
    Z = transform(V[FE], "log_z"); km = KMeans(3, n_init=10, random_state=0).fit(Z); V = V.assign(region=km.labels_)
    order = V.groupby("region").dur_e_bb_r.median().sort_values().index; names = {}
    hf = V.groupby("region").hf_816_24_r.median()
    short = [r for r in order[:2]]; names[min(short, key=lambda r: hf[r])] = "A short, HF-poor"; names[max(short, key=lambda r: hf[r])] = "B short, HF-rich"
    names[order[2]] = "C long"; V["region"] = V.region.map(names)
    res = dict(n=len(V), size=V.region.value_counts(normalize=True).round(3).to_dict(),
               medians=V.groupby("region")[FE + ["M", "snr_db", "n_sta", "surf_elev_km"]].median().round(2).to_dict(orient="index"))
    R = pd.read_parquet(os.path.join(LAB, "events.parquet")); R = R[~R.group.isin(["su", "noise"])].dropna(subset=FE)
    lab = km.predict(transform(R[FE], "log_z", ref=V[FE])); R["region"] = pd.Series(lab, index=R.index).map(names)
    res["references"] = pd.crosstab(R.group, R.region).to_dict(orient="index")
    H = V[(V.year >= 2020) & (V.sens >= 0.5)]
    res["heard"] = H.groupby("region").fire.agg(["count", "mean"]).round(3).to_dict(orient="index")
    res["cls"] = pd.crosstab(V.region, V.cls, normalize="index").round(3).to_dict(orient="index")
    S = pd.read_parquet(os.path.join(CAT, "stations.parquet")); halves = {}
    for h, sel in (("odd", S["rank"] % 2 == 1), ("even", S["rank"] % 2 == 0)):
        T = PC.event_table(S[sel]).set_index("id"); T = T[[f for f in FE]].dropna()
        halves[h] = pd.Series(km.predict(transform(T[FE], "log_z", ref=V[FE])), index=T.index).map(names)
    j = halves["odd"].index.intersection(halves["even"].index)
    ct = pd.crosstab(halves["odd"].loc[j], halves["even"].loc[j])
    res["halves_agree"] = round(float((halves["odd"].loc[j] == halves["even"].loc[j]).mean()), 3); res["halves_n"] = int(len(j))
    res["halves_ari"] = round(float(adjusted_rand_score(halves["odd"].loc[j], halves["even"].loc[j])), 3)
    res["halves_table"] = ct.to_dict(orient="index")
    rng = np.random.default_rng(0); Nz = nulls(Z, "copula", rng)()
    lab_n = KMeans(3, n_init=10, random_state=0).fit(Nz).labels_
    res["copula_null_size"] = (pd.Series(lab_n).value_counts(normalize=True).round(3)).tolist()
    return res


def main():
    os.makedirs(O, exist_ok=True)
    V = pd.read_parquet(os.path.join(CAT, "events.parquet")).dropna(subset=FE).reset_index(drop=True)
    G = grid(V); G.to_csv(os.path.join(O, "grid.csv"), index=False)
    res = regions(V); json.dump(res, open(os.path.join(O, "regions.json"), "w"), indent=1, default=str)
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    print("GRID_DONE", flush=True)


if __name__ == "__main__":
    main()
