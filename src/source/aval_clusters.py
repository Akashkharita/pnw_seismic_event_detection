"""Do avalanches (snow + rock-ice) fall into distinct groups by their seismic character? (9 Dec 2026)

Events: every avalanche in the Reference Gallery (dashboard/ref_gallery/data.js): snow avalanche (Rainier refs + ESEC
Cascades) and rock-ice avalanche (Rainier Nisqually 2011 ESEC, ESEC Cascades, ESEC Alps). The only record all of them share
is full_net/wave3c (1-3 nearest three-component sites, t0 - 60 ... t0 + 240 s), so every feature is measured there, on Z,
1-16 Hz (lowest sampling rate 40 Hz):
  onset   first sample from -30 s where the 1-s 2-16 Hz envelope stays > 3 x noise for >= 1 s (noise -55 ... -10 s)
  rise    onset -> peak of the 2-s envelope (s)            dur50 / dur20  time the 2-s envelope is >= 50 / 20 % of peak
  dur3n   onset -> last second above 3 x noise (s; capped at the record end, flagged)
  asym    rise / dur20 (early peak -> small)               n_pulse  2-s envelope peaks with prominence >= 25 % of peak
  fc, fc_early, fc_late   spectral centroid (1-16 Hz) of the event (envelope >= 20 % of peak), before / after the peak
  glide   log2(fc_late / fc_early) (frequency falling with time -> negative)
  hf      log10 energy 5-16 Hz / 1-5 Hz over the event      kurt  kurtosis of the 1-16 Hz trace in the event
  P       PhaseNet 'instance' highest P probability from onset - 3 to peak + 2 s (audit/su3d pn_wide stations)
Event value: highest-SNR site (design A) and median over sites with SNR >= 15 dB (design B).
Distance: each feature is regressed on log10 distance (Theil-Sen) and the residual is used (design R); raw values too.
Clustering, fixed before looking: standardised features -> (1) Gaussian mixture k = 1..5, BIC (k = 1 means no groups);
(2) Ward k = 2..5, silhouette vs the same silhouette on 200 Gaussian surrogates with the data's covariance (a real group
structure must beat the surrogates); (3) bootstrap stability (ARI of k-means k = 2..4 on resamples).
Then: what the best split follows (class, region, distance, volume, month, SNR), Spearman of each feature with distance.
  ~/miniconda3/envs/surface/bin/python src/source/aval_clusters.py
Out: W/audit/aval_clusters/{features.csv, result.json}
"""
import os, json, warnings
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert, find_peaks
from scipy.stats import kurtosis, spearmanr, theilslopes
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/aval_clusters"; I3 = f"{W}/full_net/wave3c"; PRE = 60.0
HERE = os.path.dirname(os.path.abspath(__file__)); GAL = os.path.join(HERE, "..", "..", "dashboard", "ref_gallery", "data.js")
FEATS = ["rise", "dur50", "dur20", "dur3n", "asym", "n_pulse", "fc", "fc_early", "fc_late", "glide", "hf", "kurt", "P"]
LOGF = ["rise", "dur50", "dur20", "dur3n"]          # clustered on log10
SEED, NB, NS = 0, 200, 200


def bp(x, fs, lo, hi):
    return sosfiltfilt(butter(4, [lo, min(hi, 0.45 * fs)], btype="band", fs=fs, output="sos"), x - np.mean(x))


def smooth_env(y, fs, sec):
    n = max(1, int(fs * sec)); return np.convolve(np.abs(hilbert(y)), np.ones(n) / n, "same")


def centroid(y, fs, m):
    if m.sum() < fs:
        return np.nan
    f = np.fft.rfftfreq(int(m.sum()), 1 / fs); P = np.abs(np.fft.rfft(y[m] * np.hanning(m.sum()))) ** 2; b = (f >= 1) & (f <= 16)
    return float((f[b] * P[b]).sum() / P[b].sum())


def site(x, fs, off):
    y = bp(x, fs, 1.0, 16.0); t = np.arange(len(y)) / fs - off
    e1 = smooth_env(bp(x, fs, 2.0, 16.0), fs, 1.0); e2 = smooth_env(y, fs, 2.0)
    nm = (t >= -55) & (t < -10); n1, n2 = np.median(e1[nm]) + 1e-20, np.median(e2[nm]) + 1e-20
    sr = (t >= -30) & (t <= 200); ip = int(np.argmax(np.where(sr, e2, -np.inf))); snr = 20 * np.log10(e2[ip] / n2)
    if snr < 10:
        return None
    k = int(fs); above = (e1 > 3 * n1) & (t >= -30) & (t <= t[ip]); run = np.convolve(above, np.ones(k), "same") >= k - 1; ii = np.where(run)[0]
    ton = float(t[ii[0]]) if len(ii) else float(t[ip]); tpk = float(t[ip]); pk = e2[ip]
    after = (t >= ton)
    def width(fr):
        m = after & (e2 >= fr * pk); return float(m.sum() / fs)
    a3 = np.where(after & (e1 > 3 * n1))[0]; dur3n = float(t[a3[-1]] - ton) if len(a3) else np.nan; capped = bool(len(a3) and t[a3[-1]] > t[-1] - 5)
    ev = after & (e2 >= 0.2 * pk)
    i0, i1 = np.where(ev)[0][[0, -1]]; ev = np.zeros(len(t), bool); ev[i0:i1 + 1] = True
    pre, post = ev & (t <= tpk), ev & (t > tpk)
    fe, fl = centroid(y, fs, pre), centroid(y, fs, post)
    f = np.fft.rfftfreq(int(ev.sum()), 1 / fs); P = np.abs(np.fft.rfft(y[ev] * np.hanning(ev.sum()))) ** 2
    hf = float(np.log10(P[(f >= 5) & (f <= 16)].sum() / P[(f >= 1) & (f < 5)].sum()))
    seg = e2[ev]; pks, _ = find_peaks(seg, prominence=0.25 * pk, distance=int(2 * fs))
    d20 = width(0.2)
    return dict(snr=snr, t_on=ton, rise=max(tpk - ton, 0.5), dur50=width(0.5), dur20=d20, dur3n=dur3n, capped=capped,
                asym=max(tpk - ton, 0.5) / max(d20, 1.0), n_pulse=max(len(pks), 1), fc=centroid(y, fs, ev), fc_early=fe, fc_late=fl,
                glide=float(np.log2(fl / fe)) if fe and fl else np.nan, hf=hf, kurt=float(kurtosis(y[ev])))


def measure():
    d = json.loads(open(GAL).read()[len("window.REF="):-1]); E = pd.DataFrame(d["events"])
    E = E[E.group.isin(["snow avalanche", "rock-ice avalanche"])][["id", "group", "region", "t_utc", "volume", "esec_type", "note", "d_summit"]]
    PW = pd.concat([pd.read_parquet(f"{W}/audit/{k}/pn_wide_stations.parquet") for k in ("su3d", "esec_world", "esec_alps")]).drop_duplicates(["id", "sta"])
    rows = []
    for r in E.itertuples():
        sites = np.load(f"{I3}/{r.id}.npz", allow_pickle=True)["sites"][0]
        for sta, s in sites.items():
            off = (pd.Timestamp(r.t_utc, tz="UTC") - pd.Timestamp(s["start"])).total_seconds()
            v = site(s["data"][0].astype(float), float(s["fs"]), off)
            if v is None:
                continue
            p = PW[(PW.id == r.id) & (PW.sta == sta)]
            v["P"] = float(p.p_wide.iloc[0]) if len(p) else np.nan
            rows.append(dict(id=r.id, sta=sta, d_km=float(s["d_km"]), **v))
    S = pd.DataFrame(rows).merge(E, on="id")
    os.makedirs(O, exist_ok=True); S.to_csv(f"{O}/sites.csv", index=False); return S, E


def event_table(S, design):
    if design == "A":
        V = S.loc[S.groupby("id").snr.idxmax()].copy()
    else:
        s = S[S.snr >= 15]; num = FEATS + ["d_km", "snr"]
        V = s.groupby("id")[num].median().reset_index().merge(S.drop_duplicates("id")[["id", "group", "region", "t_utc", "volume", "esec_type", "note"]], on="id")
        V["capped"] = S.groupby("id").capped.max().reindex(V.id).values
    V["ld"] = np.log10(V.d_km.clip(lower=0.3)); V["month"] = pd.to_datetime(V.t_utc).dt.month
    for f in LOGF:
        V[f] = np.log10(V[f].clip(lower=0.5))
    return V.reset_index(drop=True)


def resid(V):
    X = V[FEATS].copy()
    for f in FEATS:
        m = X[f].notna(); sl, ic, _, _ = theilslopes(X.loc[m, f], V.loc[m, "ld"]); X.loc[m, f] = X.loc[m, f] - (ic + sl * V.loc[m, "ld"])
    return X


def cluster_tests(X, rng):
    from sklearn.preprocessing import StandardScaler
    from sklearn.mixture import GaussianMixture
    from sklearn.cluster import AgglomerativeClustering, KMeans
    from sklearn.metrics import silhouette_score, adjusted_rand_score
    Z = StandardScaler().fit_transform(X.fillna(X.median()).values); n = len(Z)
    bic = {k: round(float(np.mean([GaussianMixture(k, covariance_type="diag", random_state=s, n_init=3).fit(Z).bic(Z) for s in range(5)])), 1) for k in range(1, 6)}
    C = np.cov(Z.T); res = dict(n=n, gmm_bic=bic, gmm_best_k=min(bic, key=bic.get), ward={}, stability={})
    for k in range(2, 6):
        lab = AgglomerativeClustering(k, linkage="ward").fit_predict(Z); s = silhouette_score(Z, lab)
        null = []
        for _ in range(NS):
            Y = rng.multivariate_normal(np.zeros(Z.shape[1]), C, n); null.append(silhouette_score(Y, AgglomerativeClustering(k, linkage="ward").fit_predict(Y)))
        res["ward"][k] = dict(silhouette=round(float(s), 3), null_95=round(float(np.percentile(null, 95)), 3), p=round(float((np.array(null) >= s).mean()), 3),
                              sizes=np.bincount(lab).tolist())
    for k in range(2, 5):
        base = KMeans(k, n_init=20, random_state=0).fit(Z); ari = []
        for b in range(NB):
            i = rng.integers(0, n, n); m = KMeans(k, n_init=10, random_state=b).fit(Z[i]); ari.append(adjusted_rand_score(base.predict(Z), m.predict(Z)))
        res["stability"][k] = round(float(np.median(ari)), 3)
    return res, Z


def describe(V, X, Z, k=2):
    """Ward split at k: who is in each group and which features differ (median, AUC)."""
    from sklearn.cluster import AgglomerativeClustering
    from sklearn.metrics import roc_auc_score
    lab = AgglomerativeClustering(k, linkage="ward").fit_predict(Z); V = V.assign(cl=lab); out = {}
    for c, d in V.groupby("cl"):
        out[int(c)] = dict(n=int(len(d)), cls=d.group.value_counts().to_dict(), region=d.region.value_counts().to_dict(),
                           d_km_med=round(float(d.d_km.median()), 1), snr_med=round(float(d.snr.median()), 1),
                           vol_med=None if d.volume.notna().sum() == 0 else float(d.volume.median()),
                           months=d.month.value_counts().sort_index().to_dict(), ids=d.id.tolist())
    if k == 2:
        y = (lab == 1).astype(int)
        out["feature_auc_cl1"] = {f: round(float(roc_auc_score(y, X[f].fillna(X[f].median()))), 3) for f in FEATS}
    return out


def main():
    S, E = measure(); rng = np.random.default_rng(SEED); res = dict(n_sites=len(S), n_events_measured=int(S.id.nunique()), n_events=len(E))
    from sklearn.metrics import roc_auc_score
    for design in ("A", "B"):
        V = event_table(S, design)
        V.to_csv(f"{O}/features_{design}.csv", index=False)
        r = dict(n=len(V), by_class=V.group.value_counts().to_dict(),
                 rho_with_logdist={f: round(float(spearmanr(V[f], V.ld, nan_policy="omit")[0]), 2) for f in FEATS},
                 medians_by_class=V.groupby("group")[FEATS + ["d_km", "snr"]].median().round(2).to_dict(orient="index"),
                 auc_rockice_vs_snow_raw={f: round(float(roc_auc_score((V.group == "rock-ice avalanche").astype(int), V[f].fillna(V[f].median()))), 3) for f in FEATS},
                 capped_share=round(float(V.capped.mean()), 2))
        for tr, X in (("raw", V[FEATS]), ("dist_resid", resid(V))):
            if tr == "dist_resid":
                r["auc_rockice_vs_snow_resid"] = {f: round(float(roc_auc_score((V.group == "rock-ice avalanche").astype(int), X[f].fillna(X[f].median()))), 3) for f in FEATS}
            ct, Z = cluster_tests(X, rng); ct["split_k2"] = describe(V, X, Z, 2); ct["split_k3"] = describe(V, X, Z, 3)
            r[tr] = ct; print(design, tr, json.dumps({k: ct[k] for k in ("gmm_best_k", "gmm_bic", "stability")}), json.dumps(ct["ward"]), flush=True)
        res[design] = r
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print("AVAL_CLUSTERS_DONE", flush=True)


if __name__ == "__main__":
    main()
