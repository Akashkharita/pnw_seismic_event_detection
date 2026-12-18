"""Cluster only catalog su recorded like the reference mass movements (2 Dec 2026). top_tier_clusters.py found no discrete
types in the best-recorded su and put rockfall and snow avalanche references on the same (slow) side. Here the sample is
matched to the recording conditions of the references themselves, so the clustered population looks like them.

  refs     the Rainier mass-movement references (rockfall, snow avalanche, ice fall, debris flow; refs_used.csv) with
           their conditions: M and snr3 of the largest catalog_v3 event with onset in [t0 - 60, t0 + 180] s
           (catalog_columns.parquet), distance from the summit (NaN for flow-log refs placed on the summit), and n_sta / nearest / mean station distance of the
           feature windows (ref_features.parquet); flow-log labels with a '?' in the note are flagged (uncertain)
           Shape features as the cluster_v3 sample (su_cluster._features: long-event, envelope/spectral and
           multi-station features) are computed for the references from their own windows (subtype/wave_multi,
           mora_v2_multi for NPS)
  match    for every reference with a catalog M and snr3: the K_NN nearest sample su (source_features, located, loc_ok),
           RMS distance in standardised (M, snr3, d_summit_km, near_R, mean_R, n_sta) over the conditions the reference
           has, without replacement
  tests    on the matched sample, sets source8 / allstadt (as top_tier_clusters):
             discrete  cluster_validity.metrics (gap, BIC, HDBSCAN, silhouette vs a Gaussian with the same covariance)
             clusters  KMeans k = 2..4 on matched sample, references placed in the fitted clusters (rockfall vs snow
                       avalanche crosstab, Fisher p for k = 2)
             refs      do the references themselves separate? rockfall vs snow avalanche leave-one-source-episode-out
                       AUC (logistic, same day = one episode), and silhouette of the two labels against a label shuffle
  PS_OUT=/data/wsd01/ak287/source/epoch OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/source/ref_matched_clusters.py
Out: /data/wsd01/ak287/source/epoch/ref_matched/ (refs.csv, matched.csv, result.json)
"""
import os, sys, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.stats import fisher_exact
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, silhouette_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "cluster"))
import cluster_validity as CV                                  # noqa: E402
import top_tier_clusters as TT                                 # noqa: E402
import su_cluster as SC                                        # noqa: E402

W = CV.P.W
O = os.path.join(W, "ref_matched")
MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]
WAVE = {"NPS": "/data/wsd01/ak287/subtype/mora_v2_multi"}
WAVE_DEFAULT = "/data/wsd01/ak287/subtype/wave_multi"
MATCH = ["M", "snr3", "d_summit_km", "near_R", "mean_R", "n_sta"]
K_NN, SEED = 15, 0


def _feat(a):
    rid, p = a
    import obspy
    from su_features import extract_features, FEATURE_NAMES
    warnings.filterwarnings("ignore")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    L = [(SC.F.long_features(x, fs), x, fs, ns) for x, fs, ns in zip(z["data"], z["fs"], z["stations"])]
    L = sorted([l for l in L if np.isfinite(l[0]["L_dur_noise_s"])], key=lambda l: -l[0]["L_snr_db"])[:3]
    out = dict(id=rid)
    if L:
        out.update(pd.DataFrame([l[0] for l in L]).median().to_dict())
        E = []
        for _, x, fs, _ in L:
            f = extract_features(obspy.Trace(np.asarray(x, np.float64), header=dict(sampling_rate=float(fs))), pre_seconds=SC.F.LONG_PRE)
            if np.isfinite(f.get("duration_s", np.nan)):
                E.append(f)
        if E:
            out.update({k: v for k, v in pd.DataFrame(E).median().items() if k in FEATURE_NAMES})
    out.update(SC.F.multi_features(z, SC.SUMMIT))
    return out


def refs():
    U = pd.read_csv(os.path.join(W, "refs_used.csv")); U = U[U.cls.isin(MM)].copy()
    N = pd.read_csv("/data/wsd01/ak287/subtype/refs.csv", usecols=["id", "note"])
    U = U.merge(N, on="id", how="left")
    U["uncertain"] = U.note.fillna("").str.contains(r"\?")
    U["t0"] = pd.to_datetime(U.t0, utc=True)
    C = pd.read_parquet(os.path.join(W, "catalog_columns.parquet"), columns=["id", "t", "M", "snr3"]).sort_values("t")
    t = C.t.values.astype("datetime64[s]").astype(np.int64)
    rows = []
    for r in U.itertuples():
        tv = r.t0.value // 10 ** 9; j, k = np.searchsorted(t, tv - 60), np.searchsorted(t, tv + 180)
        e = C.iloc[j:k]
        rows.append(dict(id=r.id, cat_id=e.id.iloc[int(np.argmax(e.M.to_numpy()))] if len(e) else None,
                         M=float(e.M.max()) if len(e) else np.nan, snr3=float(e.snr3.iloc[int(np.argmax(e.M.to_numpy()))]) if len(e) else np.nan))
    U = U.merge(pd.DataFrame(rows), on="id")
    la, lo = np.radians(U.lat), np.radians(U.lon)
    U["d_summit_km"] = 6371 * np.hypot(la - np.radians(46.8528), (lo - np.radians(-121.7604)) * np.cos(np.radians(46.85)))
    U.loc[U.d_summit_km < 0.05, "d_summit_km"] = np.nan             # flow-log refs without a location sit on the summit
    Fr = pd.read_parquet(os.path.join(W, "ref_features.parquet"))
    U = U.merge(Fr.drop(columns=["cls", "source"]), on="id", how="left")
    jobs = [(r.id, os.path.join(WAVE.get(r.source, WAVE_DEFAULT), f"{r.id}.npz")) for r in U.itertuples()]
    with Pool(8) as p:
        X = pd.DataFrame([x for x in p.map(_feat, jobs) if x is not None])
    U = U.merge(X[["id"] + [c for c in TT.ALLSTADT if c in X.columns]], on="id", how="left", suffixes=("", "_x"))
    return U


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    U = refs(); U.to_csv(os.path.join(O, "refs.csv"), index=False)
    res = {}
    q = lambda v: np.round(np.nanpercentile(v, [10, 50, 90]), 2).tolist()
    D, _ = TT.data()
    D = D[D.loc_ok.fillna(False)].reset_index(drop=True)
    res["conditions"] = {c: dict(refs={k: q(g[c]) for k, g in U.groupby("cls")}, sample=q(D[c]),
                                 refs_missing=int(U[c].isna().sum())) for c in MATCH}
    res["refs_n"] = U.groupby("cls").agg(n=("id", "size"), uncertain=("uncertain", "sum"), cat_match=("cat_id", lambda v: v.notna().sum())).to_dict("index")
    print("refs", res["refs_n"], "\nconditions (10/50/90 pct)", json.dumps(res["conditions"], indent=0), flush=True)

    # match
    A = U.dropna(subset=["M", "snr3"])
    mu, sd = D[MATCH].mean(), D[MATCH].std()
    Zs, Zr = ((D[MATCH] - mu) / sd).to_numpy(), ((A[MATCH] - mu) / sd).to_numpy()
    ok = np.isfinite(Zs).all(1); taken = np.zeros(len(D), bool); taken[~ok] = True; pick = []
    for i in rng.permutation(len(A)):
        d = np.where(taken, np.inf, np.sqrt(np.nanmean((Zs - Zr[i]) ** 2, 1)))     # RMS over the conditions the ref has
        j = np.argsort(d)[:K_NN]; taken[j] = True; pick += [(k, A.id.iloc[i], d[k]) for k in j]
    Mt = D.iloc[[p[0] for p in pick]].assign(ref=[p[1] for p in pick], dist=[p[2] for p in pick]).reset_index(drop=True)
    Mt.to_csv(os.path.join(O, "matched.csv"), index=False)
    res["matched"] = dict(n=len(Mt), refs_used=len(A), conditions={c: q(Mt[c]) for c in MATCH}, dist=q(Mt.dist))
    print("matched", res["matched"], flush=True)

    # tests
    lab = lambda v: v.cls.where(~v.uncertain, v.cls + " (?)")
    for s in ["source8", "allstadt"]:
        cols = TT.SOURCE8 if s == "source8" else TT.ALLSTADT
        X, qt = CV.qmap(Mt, cols)
        Xr = CV.qmap(U, cols, qt)[0]
        r = dict(discrete=CV.metrics(X, rng, f"matched/{s}"), clusters={})
        for k in [2, 3, 4]:
            km = KMeans(k, n_init=10, random_state=SEED).fit(X); rl = km.predict(Xr)
            prof = Mt.assign(cl=km.labels_).groupby("cl").agg(n=("id", "size"), rise=("rise_near", "median"), dur=("dur0_24", "median"),
                                                               fire=("fire", lambda v: float(v[Mt.loc[v.index, "sens"] >= 0.5].mean())),
                                                               redpy=("match", "mean")).round(3)
            r["clusters"][k] = dict(profile=prof.to_dict("index"), refs=pd.crosstab(lab(U), rl).to_dict("index"))
            if k == 2:
                ra = U[U.cls.isin(["rockfall", "snow avalanche"])]; rr = rl[U.cls.isin(["rockfall", "snow avalanche"]).to_numpy()]
                tab = pd.crosstab(ra.cls, rr)
                if tab.shape == (2, 2):
                    r["clusters"][k]["fisher_p_rock_vs_aval"] = round(float(fisher_exact(tab.to_numpy())[1]), 3)
            print(s, k, r["clusters"][k], flush=True)
        # refs alone: rockfall vs snow avalanche
        sel = U.cls.isin(["rockfall", "snow avalanche"]).to_numpy(); y = (U.cls[sel] == "rockfall").to_numpy().astype(int)
        Xs = Xr[sel]; ep = U.t0[sel].dt.strftime("%Y-%m-%d").to_numpy(); p = np.zeros(len(y))
        for e in np.unique(ep):
            te = ep == e
            if len(np.unique(y[~te])) == 2:
                p[te] = LogisticRegression(C=0.3, max_iter=2000).fit(Xs[~te], y[~te]).predict_proba(Xs[te])[:, 1]
        sil = silhouette_score(Xs, y); null = [silhouette_score(Xs, rng.permutation(y)) for _ in range(500)]
        r["refs_rock_vs_aval"] = dict(n_rock=int(y.sum()), n_aval=int((1 - y).sum()), loeo_auc=round(float(roc_auc_score(y, p)), 3),
                                      silhouette=round(float(sil), 3), sil_null95=round(float(np.percentile(null, 95)), 3),
                                      medians={c: dict(U[sel].groupby("cls")[c].median().round(2)) for c in cols})
        print(s, "refs rock vs aval", r["refs_rock_vs_aval"], flush=True)
        res[s] = r
        json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
