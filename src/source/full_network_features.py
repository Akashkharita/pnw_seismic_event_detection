"""Re-measure the rockfall-vs-avalanche features with the whole network (2 Dec 2026). ref_matched_clusters.py: the
features that separate the reference rockfalls from snow avalanches (2-4 Hz duration vs distance, dur_slope_24, and the
peak-time scatter, pk_scatter_24) repeat across station halves only at rho 0.05-0.2 on the 8-station windows, so the
rock-vs-avalanche score of a catalog event is mostly noise (rho 0.24). Do more stations make them repeatable?

  fetch    the ref-matched sample (ref_matched/matched.csv, located su) and the Rainier mass-movement references
           (refs_used.csv): same 12-min windows as wave_multi, but every station within MULTI_KM (feasibility.fetch_one
           with MULTI_STA = N_ALL) -> W/full_net/wave_multi/<id>.npz
  feats    per station 2-4 Hz peak time and duration above a quarter of the peak (path_site._one; no instrument response
           or site term needed for times), stations with SNR >= SNR_MIN, R from the event location (references: their
           own location; flow-log references sit on the summit); Theil-Sen vs R (as source_features.event_feats):
           dur0, dur_slope, pk_slope, pk_scatter. Station sets:
             full       all stations
             near8      the 8 nearest (as the old windows)
             odd/even   stations by distance rank, alternating (from full) -> repeatability
             near8_odd/near8_even   the same within near8
  test     repeatability (Spearman odd vs even) full vs near8; reference rockfall vs snow avalanche AUC per feature
           (bootstrap CI) full vs near8; the matched sample projected on the reference rock-vs-avalanche direction
           (logistic on full-network features + the 30 Nov spectral slopes and rise time): repeatability of the score
           and 1-D GMM BIC (1 vs 2 modes); cluster_validity.metrics on the matched sample with the full-network features
  PS_OUT=/data/wsd01/ak287/source/epoch OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/source/full_network_features.py fetch|feats|test
Out: /data/wsd01/ak287/source/epoch/full_net/ (feats.parquet, result.json)
"""
import os, sys, json, shutil, argparse, warnings
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd
from scipy.stats import spearmanr, theilslopes

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
import cluster_validity as CV                                  # noqa: E402
F = P.F

W = os.path.join(P.W, "full_net")
RM = os.path.join(P.W, "ref_matched")
MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]
N_ALL, SNR_MIN, MIN_STA, SEED = 60, P.SNR_MIN, 4, 0
TF = ["dur0", "dur_slope", "pk_slope", "pk_scatter"]
SETS = ["full", "near8", "odd", "even", "near8_odd", "near8_even"]


def events():
    Mt = pd.read_csv(os.path.join(RM, "matched.csv"), usecols=["id", "t0"])
    C = pd.read_parquet(os.path.join(P.W, "catalog_columns.parquet"), columns=["id", "lat", "lon"])
    Mt = Mt.merge(C, on="id").assign(kind="matched", cls="su")
    U = pd.read_csv(os.path.join(P.W, "refs_used.csv")); U = U[U.cls.isin(MM)].assign(kind="ref")
    E = pd.concat([Mt, U[["id", "t0", "lat", "lon", "kind", "cls"]]], ignore_index=True)
    E["t0"] = pd.to_datetime(E.t0, utc=True, format="ISO8601"); E["t1"] = E.t0
    return E


def fetch(procs=8):
    os.makedirs(os.path.join(W, "wave_multi"), exist_ok=True)
    if not os.path.exists(os.path.join(W, "channels.txt")):
        shutil.copy(os.path.join(F.W, "channels.txt"), os.path.join(W, "channels.txt"))
    F.W, F.MULTI_STA = W, N_ALL
    E = events(); S = F.stations()
    todo = [r for r in E.to_dict("records") if not os.path.exists(os.path.join(W, "wave_multi", f"{r['id']}.npz"))]
    print(len(E), "events,", len(todo), "to fetch", flush=True)
    err = 0
    with Pool(procs, F.init_worker, (Semaphore(4),)) as pool:
        for i, s in enumerate(pool.imap_unordered(F._fetch, [(r, S, "wave_multi") for r in todo], chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 50 == 0:
                print(f"fetched {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


def _tfeat(d):
    if len(d) < MIN_STA or np.ptp(d.R) < 3:
        return dict(zip(TF, [np.nan] * 4), n=len(d))
    sl, ic, _, _ = theilslopes(d.dur25, d.R); sl2, ic2, _, _ = theilslopes(d.t_peak, d.R)
    return dict(dur0=ic, dur_slope=sl, pk_slope=sl2, pk_scatter=float(np.median(np.abs(d.t_peak - (ic2 + sl2 * d.R)))), n=len(d))


def _event(a):
    eid, la, lo = a
    warnings.filterwarnings("ignore")
    p = os.path.join(W, "wave_multi", f"{eid}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    pos = dict(zip(map(str, z["stations"]), zip(z["lat"], z["lon"])))
    A = pd.DataFrame(P._one(p))
    if not len(A):
        return None
    A = A[(A.band == "2-4") & (A.snr_db >= SNR_MIN)].copy()
    k = 111.32 * np.cos(np.radians(P.SUMMIT[0]))
    A["R"] = [max(np.hypot((lo - pos[s][1]) * k, (la - pos[s][0]) * 110.57), P.R_MIN) for s in A.station]
    A = A.sort_values("R").reset_index(drop=True)
    n8 = A.head(8)
    sets = dict(full=A, near8=n8, odd=A.iloc[0::2], even=A.iloc[1::2], near8_odd=n8.iloc[0::2], near8_even=n8.iloc[1::2])
    out = dict(id=eid, n_fetched=len(z["stations"]), n_snr=len(A))
    for s, d in sets.items():
        out.update({f"{k}_{s}": v for k, v in _tfeat(d).items()})
    return out


def feats():
    P.USE_RESP = False                                          # times and durations only
    E = events()
    with Pool(16) as p:
        X = pd.DataFrame([x for x in p.map(_event, list(zip(E.id, E.lat, E.lon)), chunksize=5) if x is not None])
    X = E[["id", "kind", "cls", "t0"]].merge(X, on="id")
    X.to_parquet(os.path.join(W, "feats.parquet"), index=False)
    print(len(X), "events with features; stations fetched / SNR>=10 (median):", X.groupby("kind")[["n_fetched", "n_snr"]].median().to_dict(), flush=True)


def _auc(y, x, rng):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(x); y, x = y[ok], x[ok]
    if len(np.unique(y)) < 2:
        return None
    b = []
    for _ in range(500):
        i = rng.integers(len(y), size=len(y))
        if len(np.unique(y[i])) == 2:
            b.append(roc_auc_score(y[i], x[i]))
    return [round(float(roc_auc_score(y, x)), 3)] + np.round(np.percentile(b, [2.5, 97.5]), 3).tolist() + [int(len(y))]


def test():
    from sklearn.linear_model import LogisticRegression
    from sklearn.mixture import GaussianMixture
    rng = np.random.default_rng(SEED)
    X = pd.read_parquet(os.path.join(W, "feats.parquet"))
    old = pd.concat([pd.read_csv(os.path.join(RM, "matched.csv"), usecols=["id", "src_24_12", "src_48_24", "rise_near"]),
                     pd.read_parquet(os.path.join(P.W, "ref_features.parquet"), columns=["id", "src_24_12", "src_48_24", "rise_near"])]).drop_duplicates("id")
    X = X.merge(old, on="id", how="left")
    res = dict(n=X.kind.value_counts().to_dict(), stations=X.groupby("kind")[["n_fetched", "n_snr", "n_full", "n_near8"]].median().to_dict())
    Mt = X[X.kind == "matched"]
    res["repeat"] = {f: dict(full=round(float(spearmanr(Mt[f"{f}_odd"], Mt[f"{f}_even"], nan_policy="omit")[0]), 2),
                             near8=round(float(spearmanr(Mt[f"{f}_near8_odd"], Mt[f"{f}_near8_even"], nan_policy="omit")[0]), 2),
                             n_full=int(Mt[[f"{f}_odd", f"{f}_even"]].notna().all(1).sum()),
                             n_near8=int(Mt[[f"{f}_near8_odd", f"{f}_near8_even"]].notna().all(1).sum())) for f in TF}
    print("stations", res["stations"], "\nrepeat (odd vs even halves)", res["repeat"], flush=True)
    R = X[X.cls.isin(["rockfall", "snow avalanche"])]; y = (R.cls == "rockfall").to_numpy().astype(int)
    res["ref_auc_rock_vs_aval"] = {f"{f}_{s}": _auc(y, R[f"{f}_{s}"].to_numpy(float), rng) for f in TF for s in ["full", "near8"]}
    res["ref_medians"] = {f"{f}_{s}": X[X.kind == "ref"].groupby("cls")[f"{f}_{s}"].median().round(2).to_dict() for f in TF for s in ["full", "near8"]}
    print("ref AUC rock vs aval", res["ref_auc_rock_vs_aval"], flush=True)
    for s in ["full", "near8"]:
        cols = [f"{f}_{s}" for f in TF] + ["src_24_12", "src_48_24", "rise_near"]
        Xm, qt = CV.qmap(Mt, cols); Xr = CV.qmap(R, cols, qt)[0]
        ep = pd.to_datetime(R.t0).dt.strftime("%Y-%m-%d").to_numpy(); p = np.zeros(len(y))
        for e in np.unique(ep):
            te = ep == e
            if len(np.unique(y[~te])) == 2:
                p[te] = LogisticRegression(C=0.3, max_iter=2000).fit(Xr[~te], y[~te]).predict_proba(Xr[te])[:, 1]
        from sklearn.metrics import roc_auc_score
        m = LogisticRegression(C=0.3, max_iter=2000).fit(Xr, y)
        sc = m.decision_function(Xm)
        half = lambda h: m.decision_function(CV.qmap(Mt.assign(**{f"{f}_{s}": Mt[f"{f}_{h}" if s == "full" else f"{f}_near8_{h}"] for f in TF}), cols, qt)[0])
        z = sc.reshape(-1, 1)
        res[s] = dict(loeo_auc=round(float(roc_auc_score(y, p)), 3), coef=dict(zip(cols, np.round(m.coef_[0], 2).tolist())),
                      score_repeat=round(float(spearmanr(half("odd"), half("even"))[0]), 2),
                      bic_1_2=[round(float(GaussianMixture(k, random_state=SEED).fit(z).bic(z)), 1) for k in (1, 2)],
                      rock_like=round(float((sc > 0).mean()), 3), hist=np.histogram(sc, 20)[0].tolist(),
                      discrete=CV.metrics(Xm, rng, f"matched/{s}"))
        print(s, {k: v for k, v in res[s].items() if k != "discrete"}, flush=True)
    json.dump(res, open(os.path.join(W, "result.json"), "w"), indent=1, default=str)
    print("ALL_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["fetch", "feats", "test"]); a = ap.parse_args()
    dict(fetch=fetch, feats=feats, test=test)[a.step]()
