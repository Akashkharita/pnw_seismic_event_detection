"""Source characterisation, step 5: are the k = 4 source clusters (source_cluster.py --no-impacts) different sources, or
slices of one continuous cloud? Four checks suggested by the unsupervised-clustering literature (30 Nov 2026 review:
Johnson 2020, Jenkins 2021, Steinmann 2022, Sawi 2022, Unglert 2016/2017, Barkaoui 2021, Soubestre 2018, Duque 2020).

  discrete   on the sample su (8 features, quantile-normal as source_cluster.py), against a NULL = a Gaussian with the
             same covariance (one continuous cloud with the same correlations):
               gap statistic (KMeans, Tibshirani 2001, null as above), GMM BIC k = 1..8, Ward merge heights,
               HDBSCAN noise share, KMeans k = 4 stability (ARI) and silhouette, GMM k = 4 membership certainty.
             Variants: all events (NaN -> 0, as the clustering) and complete cases with the integer rise time
             de-quantised (+ U(-0.5, 0.5)), since point masses and integer steps can fake structure.
  synth      synthetic events with known truth through the same feature pipeline (path_site._one, corrected,
             event_feats, _near): real event geometry, station site terms, path model and per-station noise levels;
             source = impact train (alpha = 1) or smooth emergent flow (alpha = 0) or a mix alpha*impacts + (1-alpha)*flow;
             spectral slopes and levels drawn continuously. Sets: 'continuum' (alpha ~ U(0, 1)) and 'two_types'
             (alpha in {0, 1}). The discrete tests and the k = 4 clustering are rerun on each set: which tests tell a
             continuum from two types, and does a continuum also give stable clusters?
  external   (a) infrasound: binomial test of the fire share per cluster against the overall share (infra/infra_check.json)
             (b) season and hour: cluster shares per calendar month and local hour, 95% CI from resampling years
             (c) weather (ERA5 at the summit grid point, 24 h before each event): per cluster vs the other clusters in the
                 same calendar month (month-stratified AUC), p from shuffling cluster labels within month
  controls   (a) noise: can the cluster be predicted from the pre-event noise alone (per-band noise level and slopes)?
                 5-fold balanced accuracy vs chance 0.25; the same from path variables (SNR, n_sta, distance) for scale
             (b) station subsets: features from the near half / far half / odd / even ranked stations (by distance),
                 placed in the fitted clusters; agreement with the all-station cluster. near-vs-far ~ odd-vs-even = no
                 path bias left
             (c) method: z-score instead of quantile map, GMM, Ward, complete cases, no path/site correction ->
                 ARI with the main labels and the share of mass-movement references in the slow cluster
  ~/miniconda3/envs/surface/bin/python src/source/cluster_validity.py discrete|synth|external|controls
Out: W/validity/*.json (W = PS_OUT, /data/wsd01/ak287/source/epoch)
"""
import os, sys, json, argparse, tempfile
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
import source_features as SF                                   # noqa: E402

O = os.path.join(P.W, "validity")
SEED, K, NSUB, KMAX = 0, 4, 6000, 8
MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]
FS_SYN, LEN_SYN, N_SYN = 50.0, 720.0, 2500
TMP = "/data/wsd01/ak287/tmp_synth"


def cols():
    sets = json.load(open(os.path.join(P.W, "source_tests_honest.json")))["sets"]
    return [c for c in sets["all_ok"] if c != "impacts_near"]


def qmap(D, c, fit=None):
    from sklearn.preprocessing import QuantileTransformer
    qt = fit or QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED).fit(D[c])
    return np.nan_to_num(qt.transform(D[c])), qt


def main_fit(S, c):
    from sklearn.cluster import KMeans
    X, qt = qmap(S, c)
    km = KMeans(K, n_init=10, random_state=SEED).fit(X)
    slow = int(pd.Series(S.rise_near.to_numpy()).groupby(km.labels_).median().idxmax())
    return X, qt, km, slow


# ---------------------------------------------------------------- discrete
def metrics(X, rng, tag=""):
    """Discreteness metrics of X against a Gaussian with the same mean and covariance."""
    from sklearn.cluster import KMeans, HDBSCAN
    from sklearn.mixture import GaussianMixture
    from sklearn.metrics import adjusted_rand_score, silhouette_score
    from scipy.cluster.hierarchy import linkage
    X = X[rng.choice(len(X), min(NSUB, len(X)), replace=False)]
    mu, C = X.mean(0), np.cov(X.T)
    null = lambda: rng.multivariate_normal(mu, C, len(X))
    logw = lambda Z, k: np.log(KMeans(k, n_init=4, random_state=SEED).fit(Z).inertia_) if k > 1 else np.log(((Z - Z.mean(0)) ** 2).sum())
    N = [null() for _ in range(10)]
    gap, sd = [], []
    for k in range(1, KMAX + 1):
        ln = np.array([logw(Z, k) for Z in N]); gap.append(float(ln.mean() - logw(X, k))); sd.append(float(ln.std() * np.sqrt(1.1)))
    k_gap = next((k for k in range(1, KMAX) if gap[k - 1] >= gap[k] - sd[k]), KMAX)
    bic = lambda Z: [float(GaussianMixture(k, covariance_type="full", n_init=2, random_state=SEED).fit(Z).bic(Z)) for k in range(1, KMAX + 1)]
    b, bn = bic(X), bic(N[0])
    ward = lambda Z: linkage(Z[:4000], "ward")[-12:, 2][::-1].tolist()
    hd = lambda Z: (lambda l: dict(n_clusters=int(l.max() + 1), noise=round(float((l < 0).mean()), 3)))(HDBSCAN(min_cluster_size=100).fit(Z).labels_)

    def stab(Z):
        lab = KMeans(K, n_init=10, random_state=SEED).fit(Z).labels_; a = []
        for i in range(5):
            j = rng.choice(len(Z), int(0.8 * len(Z)), replace=False)
            a.append(adjusted_rand_score(lab[j], KMeans(K, n_init=4, random_state=i + 1).fit(Z[j]).labels_))
        return round(float(np.mean(a)), 3), round(float(silhouette_score(Z, lab, sample_size=4000, random_state=SEED)), 3)

    def cert(Z):
        p = GaussianMixture(K, covariance_type="full", n_init=2, random_state=SEED).fit(Z).predict_proba(Z).max(1)
        return dict(share_gt_090=round(float((p > 0.9).mean()), 3), median=round(float(np.median(p)), 3), hist=np.histogram(p, np.linspace(0.25, 1, 16))[0].tolist())

    s, sn = stab(X), stab(N[0])
    out = dict(n=len(X), gap=gap, gap_sd=sd, k_gap=k_gap, bic=b, bic_null=bn, k_bic=int(np.argmin(b) + 1), k_bic_null=int(np.argmin(bn) + 1),
               ward=ward(X), ward_null=ward(N[0]), hdbscan=hd(X), hdbscan_null=hd(N[0]),
               ari_k4=s[0], sil_k4=s[1], ari_k4_null=sn[0], sil_k4_null=sn[1], cert=cert(X), cert_null=cert(N[0]))
    print(tag, {k: v for k, v in out.items() if not isinstance(v, list) and k not in ("cert", "cert_null")}, "| cert", out["cert"]["share_gt_090"], "null", out["cert_null"]["share_gt_090"], flush=True)
    return out


def discrete():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet")); c = cols()
    X, _ = qmap(S, c)
    D = S.dropna(subset=c).copy(); D["rise_near"] = D.rise_near + rng.uniform(-0.5, 0.5, len(D))
    Xc, _ = qmap(D, c)
    out = dict(cols=c, all=metrics(X, rng, "all"), complete_dequant=metrics(Xc, rng, "complete"))
    json.dump(out, open(os.path.join(O, "discrete.json"), "w"), indent=1)
    print("DISCRETE_DONE", flush=True)


# ---------------------------------------------------------------- synth
def _bandnoise(rng, n, fs, f1, f2):
    x = ss.sosfiltfilt(ss.butter(4, [f1, f2], "bandpass", fs=fs, output="sos"), rng.standard_normal(n))
    return x / x.std()


def _source_env(rng, alpha, fs):
    n = int(150 * fs); t = np.arange(n) / fs
    T = rng.uniform(10, 60)
    imp = np.zeros(n)
    for ti in rng.uniform(0, T, 1 + rng.poisson(4)):
        tau = rng.uniform(0.5, 2.0); a = rng.lognormal(0, 0.5)
        imp += np.where(t >= ti, a * np.exp(-(t - ti) / tau), 0)
    tr, td = rng.uniform(5, 40), rng.uniform(10, 60)
    flow = np.where(t < tr, (t / tr) ** 2, np.exp(-(t - tr) / td))
    e = alpha * imp / imp.max() + (1 - alpha) * flow / flow.max()
    return e / e.max()


def _synth_one(job):
    eid, sta, R, noise, S, alpha, seed = job
    rng = np.random.default_rng(seed); fs = FS_SYN; n = int(LEN_SYN * fs); t0 = P.F.LONG_PRE
    m = _M; G = _G
    src = _source_env(rng, alpha, fs)
    data = []
    for s, r, nz in zip(sta, R, noise):
        tau = 0.5 + 0.3 * r; k = np.exp(-np.arange(int(8 * tau * fs)) / (tau * fs)); k /= k.sum()
        e = np.sqrt(np.convolve(src ** 2, k)[:len(src)]); e /= e.max()
        env = np.zeros(n); i0 = int((t0 + r / 2.0) * fs); env[i0:i0 + len(e)] = e[:max(0, n - i0)]
        x = np.zeros(n)
        for (f1, f2) in P.BANDS:
            b = f"{f1}-{f2}"
            amp = 10 ** (S[b] + G[b].get(s, 0) - P.N_SPREAD * np.log10(r) - m["model"][b]["K"] * r)
            x += amp * env * _bandnoise(rng, n, fs, f1, f2) + nz[b] * _bandnoise(rng, n, fs, f1, f2)
        data.append(x.astype(np.float32))
    p = os.path.join(TMP, f"{eid}.npz")
    np.savez(p, data=np.array(data, dtype=object), fs=np.full(len(sta), fs), stations=np.array(sta), scale=np.ones(len(sta)),
             channel=np.array(["HHZ"] * len(sta)), start=np.array("2020-01-01T00:00:00"))
    rows = P._one(p); near = {s: SF._near((p, s)) for s in sta}
    os.remove(p)
    return rows, near


def synth():
    os.makedirs(O, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    P.USE_RESP = False
    global _M, _G
    _M = json.load(open(os.path.join(P.W, "model2.json"))); _G = json.load(open(os.path.join(P.W, "eq_site.json")))["site"]
    rng = np.random.default_rng(SEED)
    A = P.load(); A = A[(A.label == "su") & (A.loc_basis == "catalog") & A.station.isin(set(_G["2-4"]))].copy()
    A["noise"] = A.amp / 10 ** (A.snr_db / 20)
    Nz = A.pivot_table(index=["id", "station"], columns="band", values="noise").dropna()
    Rr = A.groupby(["id", "station"]).R.first()
    real = pd.read_parquet(os.path.join(P.W, "source_features.parquet"))
    Cc = SF.corrected(A, _M, _G); Sv = Cc.groupby(["id", "band"]).c.median().unstack().dropna()
    lev = Sv["2-4"].to_numpy(); d1, d2, d3 = (Sv["2-4"] - Sv["1-2"]), (Sv["4-8"] - Sv["2-4"]), (Sv["8-16"] - Sv["4-8"])
    ids = Nz.index.get_level_values(0).unique().to_numpy()
    out = {}
    for name in ["continuum", "two_types"]:
        jobs, truth = [], []
        for i in range(N_SYN):
            eid = rng.choice(ids); z = Nz.loc[eid]
            if len(z) < SF.MIN_STA:
                continue
            l24 = rng.normal(np.mean(lev), np.std(lev))
            sl = [rng.normal(d.mean(), d.std()) for d in (d1, d2, d3)]
            S = {"2-4": l24, "1-2": l24 - sl[0], "4-8": l24 + sl[1], "8-16": l24 + sl[1] + sl[2]}
            alpha = rng.uniform() if name == "continuum" else float(rng.integers(2))
            sid = f"syn_{name}_{i}"
            jobs.append((sid, list(z.index), [float(Rr.loc[(eid, s)]) for s in z.index], [z.loc[s].to_dict() for s in z.index], S, alpha, int(rng.integers(1 << 31))))
            truth.append(dict(id=sid, alpha=alpha))
        with Pool(16) as p:
            res = p.map(_synth_one, jobs, chunksize=10)
        rows = [r for rr, _ in res for r in rr]; near = {j[0]: nn for j, (_, nn) in zip(jobs, res)}
        Asyn = pd.DataFrame(rows).merge(pd.DataFrame([dict(id=j[0], station=s, R=r) for j in jobs for s, r in zip(j[1], j[2])]), on=["id", "station"])
        Fe = SF.event_feats(SF.corrected(Asyn, _M, _G)).merge(pd.DataFrame(truth), on="id")
        Fe = Fe.join(pd.DataFrame([near[i].get(s, dict(rise_near=np.nan, impacts_near=np.nan)) if isinstance(s, str) else dict(rise_near=np.nan, impacts_near=np.nan)
                                   for i, s in zip(Fe.id, Fe.near_sta)], index=Fe.index))
        Fe.to_parquet(os.path.join(O, f"synth_{name}.parquet"), index=False)
        print(name, len(Fe), "events; coverage", Fe[cols()].notna().mean().round(2).to_dict(), flush=True)
        out[name] = synth_eval(Fe, real)
    json.dump(out, open(os.path.join(O, "synth.json"), "w"), indent=1)
    print("SYNTH_DONE", flush=True)


def synth_eval(Fe, real):
    from sklearn.cluster import KMeans
    from scipy.stats import spearmanr
    rng = np.random.default_rng(SEED); c = cols()
    X, _ = qmap(Fe, c)
    r = dict(n=len(Fe), metrics=metrics(X, rng, "synth"))
    lab = KMeans(K, n_init=10, random_state=SEED).fit(X).labels_
    r["alpha_by_cluster"] = {str(k): [round(float(np.percentile(Fe.alpha[lab == k], q)), 2) for q in (10, 50, 90)] for k in range(K)}
    r["rho_alpha"] = {f: round(float(spearmanr(Fe[f], Fe.alpha, nan_policy="omit")[0]), 3) for f in c + ["impacts_near"]}
    r["feature_ranges"] = {f: [round(float(np.nanpercentile(Fe[f], q)), 2) for q in (10, 50, 90)] for f in c}
    r["real_ranges"] = {f: [round(float(np.nanpercentile(real[f], q)), 2) for q in (10, 50, 90)] for f in c}
    print("  alpha by cluster", r["alpha_by_cluster"], "rho", r["rho_alpha"], flush=True)
    return r


# ---------------------------------------------------------------- external
def labels():
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"))
    L = pd.read_csv(os.path.join(P.W, "cluster", f"labels_all_ok_noimp_k{K}.csv"))
    S = S.merge(L, on="id"); slow = int(S.groupby("cluster").rise_near.median().idxmax())
    return S, slow


def external():
    from scipy.stats import binomtest
    from source_tests import auc
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    S, slow = labels(); out = dict(slow=slow)
    I = json.load(open(os.path.join(P.W, "infra", "infra_check.json")))["cluster_counts"]
    f, nf = pd.Series(I["True"]), pd.Series(I["False"]); p0 = f.sum() / (f.sum() + nf.sum())
    out["infra"] = {k: dict(fire=int(f[k]), n=int(f[k] + nf[k]), share=round(float(f[k] / (f[k] + nf[k])), 3),
                            p=float(binomtest(int(f[k]), int(f[k] + nf[k]), p0).pvalue)) for k in f.index}
    out["infra_base"] = round(float(p0), 3)
    t = pd.to_datetime(S.t0, utc=True, format="ISO8601"); loc = t.dt.tz_convert("America/Los_Angeles")
    S["month"], S["hour"], S["yr"] = loc.dt.month, loc.dt.hour, loc.dt.year
    yrs = S.yr.unique()

    def shares(by):
        base = pd.crosstab(S[by], S.cluster, normalize="index")
        bs = []
        for _ in range(300):
            Y = pd.concat([S[S.yr == y] for y in rng.choice(yrs, len(yrs))])
            bs.append(pd.crosstab(Y[by], Y.cluster, normalize="index").reindex(index=base.index, columns=base.columns))
        lo = pd.concat(bs).groupby(level=0).quantile(0.025); hi = pd.concat(bs).groupby(level=0).quantile(0.975)
        return {str(k): dict(share=base[k].round(3).tolist(), lo=lo[k].round(3).tolist(), hi=hi[k].round(3).tolist()) for k in base.columns} | dict(index=base.index.tolist())
    out["month"], out["hour"] = shares("month"), shares("hour")
    j = json.load(open("/data/wsd01/ak287/trends/climate/era5_rainier_hourly.json"))["hourly"]
    W = pd.DataFrame({k: v for k, v in j.items() if k != "time"}, index=pd.to_datetime(j["time"]).tz_localize("UTC")).astype(float)
    roll = pd.DataFrame(dict(temp24=W.temperature_2m.rolling(24).mean(), rain24=W.rain.rolling(24).sum(), snow24=W.snowfall.rolling(24).sum(),
                             gust24=W.wind_gusts_10m.rolling(24).max(), temp72=W.temperature_2m.rolling(72).mean()))
    ix = roll.index.searchsorted(t.dt.floor("h"), side="right") - 1
    ok = (ix >= 0) & (ix < len(roll))
    for v in roll:
        S[v] = np.where(ok, roll[v].to_numpy()[np.clip(ix, 0, len(roll) - 1)], np.nan)
    S = S[np.isfinite(S[list(roll)]).all(1)]

    def strat_auc(y, x, m):
        num = den = 0.0
        for mo in np.unique(m):
            a, b = x[(m == mo) & y], x[(m == mo) & ~y]
            if len(a) >= 10 and len(b) >= 10:
                a = a if len(a) <= 2000 else rng.choice(a, 2000, replace=False); b = b if len(b) <= 2000 else rng.choice(b, 2000, replace=False)
                w = min(len(a), len(b)); num += w * auc(a, b); den += w
        return num / den
    out["weather"] = {}
    for k in sorted(S.cluster.unique()):
        out["weather"][str(k)] = {}
        for v in roll:
            y = (S.cluster == k).to_numpy(); x = S[v].to_numpy(); m = S.month.to_numpy()
            a = strat_auc(y, x, m)
            null = []
            for _ in range(100):
                yy = y.copy()
                for mo in np.unique(m):
                    i = np.where(m == mo)[0]; yy[i] = rng.permutation(yy[i])
                null.append(strat_auc(yy, x, m))
            out["weather"][str(k)][v] = dict(auc=round(a, 3), p=float((np.abs(np.array(null) - 0.5) >= abs(a - 0.5)).mean()))
        print("weather cluster", k, out["weather"][str(k)], flush=True)
    json.dump(out, open(os.path.join(O, "external.json"), "w"), indent=1)
    print("infra", out["infra"], "\nEXTERNAL_DONE", flush=True)


# ---------------------------------------------------------------- controls
def controls():
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score, adjusted_rand_score
    from sklearn.cluster import KMeans, AgglomerativeClustering
    from sklearn.mixture import GaussianMixture
    from scipy.stats import spearmanr
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED); c = cols(); out = {}
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"))
    X, qt, km, slow = main_fit(S, c); lab = km.labels_; S["cluster"] = lab
    m = json.load(open(os.path.join(P.W, "model2.json"))); G = json.load(open(os.path.join(P.W, "eq_site.json")))["site"]
    A = P.load(); A = A[(A.label == "su") & (A.loc_basis == "catalog")]
    # (a) noise
    A["lnz"] = np.log10(A.amp) - A.snr_db / 20
    Nz = A.groupby(["id", "band"]).lnz.median().unstack()
    Nz["s1"], Nz["s2"], Nz["s3"] = Nz["2-4"] - Nz["1-2"], Nz["4-8"] - Nz["2-4"], Nz["8-16"] - Nz["4-8"]
    D = S.set_index("id").join(Nz, how="inner").dropna(subset=list(Nz.columns))
    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    ba = lambda Z: round(float(balanced_accuracy_score(D.cluster, cross_val_predict(LogisticRegression(max_iter=3000), (Z - Z.mean(0)) / Z.std(0), D.cluster, cv=cv))), 3)
    out["noise"] = dict(n=len(D), from_noise=ba(D[list(Nz.columns)].to_numpy(float)), from_path=ba(D[["snr3", "n_sta", "mean_R", "near_R"]].fillna(0).to_numpy(float)),
                        from_features=ba(X[S.id.isin(D.index).to_numpy()]), chance=0.25)
    print("noise", out["noise"], flush=True)
    # (b) station subsets
    C = SF.corrected(A, m, G)
    C["rk"] = C[C.band == "2-4"].groupby("id").R.rank(method="first")
    C["rk"] = C.groupby(["id", "station"]).rk.transform("max"); C["nn"] = C.groupby("id").rk.transform("max")
    C = C.dropna(subset=["rk"])
    subs = {"near": C.rk <= C.nn / 2, "far": C.rk > C.nn / 2, "odd": C.rk % 2 == 1, "even": C.rk % 2 == 0}
    SF.MIN_STA = 3; F = {}
    wd = os.path.join(P.CL, "wave_multi")
    for k, sel in subs.items():
        Fe = SF.add_near(SF.event_feats(C[sel]), wd).merge(S[["id", "cluster"]], on="id")
        Fe = Fe.dropna(subset=c)
        Fe["sub"] = km.predict(qmap(Fe, c, qt)[0]); F[k] = Fe.set_index("id"); Fe.to_parquet(os.path.join(O, f"subset_{k}.parquet"), index=False)
        print(k, len(Fe), "agree", round(float((Fe["sub"] == Fe.cluster).mean()), 3), flush=True)
    SF.MIN_STA = 4
    def pair(a, b):
        j = F[a].index.intersection(F[b].index)
        return dict(n=len(j), agree=round(float((F[a].loc[j, "sub"] == F[b].loc[j, "sub"]).mean()), 3), ari=round(float(adjusted_rand_score(F[a].loc[j, "sub"], F[b].loc[j, "sub"])), 3),
                    slow_a=round(float((F[a].loc[j, "sub"] == slow).mean()), 3), slow_b=round(float((F[b].loc[j, "sub"] == slow).mean()), 3),
                    rho={f: round(float(spearmanr(F[a].loc[j, f], F[b].loc[j, f], nan_policy="omit")[0]), 3) for f in c})
    out["subsets"] = dict(near_far=pair("near", "far"), odd_even=pair("odd", "even"),
                          vs_all={k: round(float((F[k]["sub"] == F[k].cluster).mean()), 3) for k in F})
    print("subsets", {k: (v["agree"], v["ari"]) for k, v in out["subsets"].items() if isinstance(v, dict) and "agree" in v}, flush=True)
    # (c) method
    Fr = pd.read_parquet(os.path.join(P.W, "ref_features.parquet"))
    def refshare(labs_ref, sl):
        return {k: round(float((labs_ref[Fr.cls.to_numpy() == k] == sl).mean()), 2) for k in MM + ["icequake", "summit LF"]}
    def slow_of(l, ids):
        return int(S.set_index("id").loc[ids].rise_near.groupby(l).median().idxmax())
    meth = {}
    Z = S[c].fillna(S[c].median()); mu, sd = Z.mean(), Z.std()
    kz = KMeans(K, n_init=10, random_state=SEED).fit((Z - mu) / sd); l = kz.labels_; s = slow_of(l, S.id)
    meth["zscore"] = dict(ari=adjusted_rand_score(lab, l), refs=refshare(kz.predict((Fr[c].fillna(S[c].median()) - mu) / sd), s))
    gm = GaussianMixture(K, covariance_type="full", n_init=3, random_state=SEED).fit(X); l = gm.predict(X); s = slow_of(l, S.id)
    meth["gmm"] = dict(ari=adjusted_rand_score(lab, l), refs=refshare(gm.predict(qmap(Fr, c, qt)[0]), s))
    j = rng.choice(len(X), 8000, replace=False); w = AgglomerativeClustering(K, linkage="ward").fit(X[j]).labels_
    cen = np.array([X[j][w == k].mean(0) for k in range(K)]); near = lambda Z: np.argmin(((Z[:, None, :] - cen[None]) ** 2).sum(-1), 1)
    l = near(X); s = slow_of(l, S.id); meth["ward"] = dict(ari=adjusted_rand_score(lab, l), refs=refshare(near(qmap(Fr, c, qt)[0]), s))
    cc = S[c].notna().all(1).to_numpy(); Xc, qc = qmap(S[cc], c); kc = KMeans(K, n_init=10, random_state=SEED).fit(Xc); s = slow_of(kc.labels_, S.id[cc])
    meth["complete"] = dict(ari=adjusted_rand_score(lab[cc], kc.labels_), refs=refshare(kc.predict(qmap(Fr, c, qc)[0]), s))
    G0 = {b: {k: 0.0 for k in G[b]} for b in G}; m0 = dict(model={b: dict(v, K=0.0) for b, v in m["model"].items()})
    N0, P.N_SPREAD = P.N_SPREAD, 0.0
    Sr = SF.event_feats(SF.corrected(A, m0, G0)).merge(S[["id", "rise_near"]], on="id")
    RA, R = SF.ref_rows(); Frr = SF.event_feats(SF.corrected(RA, m0, G0)).merge(Fr[["id", "rise_near", "cls"]], on="id")
    P.N_SPREAD = N0
    Xr, qr = qmap(Sr, c); kr = KMeans(K, n_init=10, random_state=SEED).fit(Xr)
    lr = pd.Series(kr.labels_, index=Sr.id).reindex(S.id); okr = lr.notna().to_numpy()
    sr = int(Sr.rise_near.groupby(kr.labels_).median().idxmax())
    lab_r = kr.predict(qmap(Frr, c, qr)[0])
    meth["no_path_site"] = dict(ari=adjusted_rand_score(lab[okr], lr[okr].astype(int)),
                                refs={k: round(float((lab_r[Frr.cls.to_numpy() == k] == sr).mean()), 2) for k in MM + ["icequake", "summit LF"]})
    meth["main"] = dict(ari=1.0, refs=refshare(km.predict(qmap(Fr, c, qt)[0]), slow))
    out["method"] = {k: dict(ari=round(float(v["ari"]), 3), refs=v["refs"]) for k, v in meth.items()}
    for k, v in out["method"].items():
        print("method", k, v, flush=True)
    json.dump(out, open(os.path.join(O, "controls.json"), "w"), indent=1)
    print("CONTROLS_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["discrete", "synth", "external", "controls"]); a = ap.parse_args()
    {"discrete": discrete, "synth": synth, "external": external, "controls": controls}[a.step]()
