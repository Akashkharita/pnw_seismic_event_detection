"""Are some PNSN summit earthquakes surface mass movements? 8 of the 85 summit LF references (PNSN earthquakes within
2 km of the summit that our catalog calls su) are heard on infrasound, and those 8 are bigger, late-summer and have a
moving amplitude centroid. Here: every PNSN earthquake within SUMMIT_KM of the summit since the infrasound arrays
started (~2.5k), whatever our catalog calls it.

  pop      PNSN catalog (data/label_rules/pnsn_eq_100km.csv) within SUMMIT_KM, t >= infrasound.T_START; our label and
           top station from the final catalog (pnsn_evid), else SEIS_FALLBACK for the seismic peak
  fetch_infra  infrasound as catalog_infra.fetch_one (one element per array within 30 km, top-station seismic trace)
  fetch_multi  vertical seismic at up to 8 stations within 25 km (feasibility.fetch_one, wave_multi) for the
           multi-station features (amplitude-centroid shift = a moving source)
  test     C79 rule (>= 3 arrays, SNR >= 6 dB, within 10 s of the acoustic arrival) and the shifted-rule chance rate
           (direct_shares.SHIFT_S); pre-set hypotheses:
             H1  summit quakes fire above chance (excess fire - shifted, day-block bootstrap CI > 0)
             H2  at fixed magnitude and coverage (arrays within 15 km), heard more often in Aug-Oct (logistic
                 coefficient, bootstrap CI > 0)
             H3  at fixed magnitude, heard quakes have a larger amplitude-centroid shift (M_centroid_shift_km,
                 magnitude-matched AUC, bootstrap CI > 0.5)
           plus heard share by magnitude, our label, depth, year
  ~/miniconda3/envs/surface/bin/python src/subtype/summit_quakes.py pop|fetch_infra|fetch_multi|test
Out: /data/wsd01/ak287/subtype/summit_q/ (pop.csv, <id>.npz, result.json); wave_multi/<id>.npz in feasibility.W
"""
import os, sys, json, argparse
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F                                        # noqa: E402
import infrasound as I                                         # noqa: E402
import catalog_infra as CI                                     # noqa: E402
import direct_shares as DS                                     # noqa: E402

D = os.path.join(F.W, "summit_q")
PNSN = os.path.join(F.REPO, "data", "label_rules", "pnsn_eq_100km.csv")
SUMMIT_KM, SEIS_FALLBACK, COVER_KM, NB, SEED = 2.0, "UW.RCM", 15.0, 500, 0
TZ = "America/Los_Angeles"


def pop():
    os.makedirs(D, exist_ok=True)
    P = pd.read_csv(PNSN); P["t"] = pd.to_datetime(P.time, utc=True, format="ISO8601")
    la, lo = F.VOLC["Rainier"][:2]
    P["d_summit_km"] = F.km(P.latitude, P.longitude, la, lo)
    P = P[(P.d_summit_km <= SUMMIT_KM) & (P.t >= pd.Timestamp(I.T_START, tz="UTC"))]
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["pnsn_evid", "label", "top_station", "M"])
    C = C[C.pnsn_evid.notna()].drop_duplicates("pnsn_evid")
    P = P.merge(C.rename(columns={"pnsn_evid": "id_pnsn", "M": "M_ours"}), left_on="id", right_on="id_pnsn", how="left")
    P["label"] = P.label.fillna("none")
    P["top_station"] = P.top_station.where(P.top_station.notna(), SEIS_FALLBACK)
    R = pd.DataFrame(dict(id="pq" + P.id.str.replace("uw", ""), evid=P.id, t0=P.t, t_onset=P.t, t1=P.t + pd.Timedelta(seconds=F.MIN_EVENT_S),
                          lat=P.latitude, lon=P.longitude, depth=P.depth, mag=P.mag, label=P.label, top_station=P.top_station,
                          M_ours=P.M_ours, volcano="Rainier"))
    R.to_csv(os.path.join(D, "pop.csv"), index=False)
    print(len(R), "summit quakes;", R.label.value_counts().to_dict())


def fetch_infra():
    import threading, relabel_stream
    relabel_stream.IRIS_LOCK = threading.Semaphore(4)
    CI.D = D
    S = pd.read_csv(os.path.join(I.D, "stations.csv"), dtype={"loc": str}, keep_default_na=False)
    S["start"] = pd.to_datetime(S.start, utc=True); S["end"] = pd.to_datetime(S.end, utc=True)
    S["lat"] = S.lat.astype(float); S["lon"] = S.lon.astype(float)
    E = pd.read_csv(os.path.join(D, "pop.csv")).to_dict("records")

    def one(r):
        try:
            return CI.fetch_one(r, S)
        except Exception as ex:
            return "error " + repr(ex)[:100]
    err = 0
    with ThreadPoolExecutor(6) as ex:
        for i, n in enumerate(ex.map(one, E)):
            err += str(n).startswith("error")
            if i % 100 == 0 or str(n).startswith("error"):
                print(f"{i + 1}/{len(E)} errors {err}: {n}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


def fetch_multi():
    from multiprocessing import Pool, Semaphore
    os.makedirs(os.path.join(F.W, "wave_multi"), exist_ok=True)
    R = pd.read_csv(os.path.join(D, "pop.csv"), parse_dates=["t0", "t1"])
    S = F.stations()
    todo = [r for r in R.to_dict("records") if not os.path.exists(os.path.join(F.W, "wave_multi", f"{r['id']}.npz"))]
    print(len(todo), "to fetch", flush=True)
    err = 0
    with Pool(6, F.init_worker, (Semaphore(4),)) as pool:
        for i, s in enumerate(pool.imap_unordered(F._fetch, [(r, S, "wave_multi") for r in todo], chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 100 == 0:
                print(f"fetched {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


def _one(r):
    p = os.path.join(D, f"{r['id']}.npz")
    out = dict(id=r["id"])
    if os.path.exists(p):
        z = np.load(p, allow_pickle=True)
        if float(z["seis_fs"]) > 0:
            _, s_t = I.snr_and_peak(np.asarray(z["seis"], float), float(z["seis_fs"]))
            rows = [(float(d), *I.snr_and_peak(np.asarray(x, float), fs)) for x, fs, d in zip(z["data"], z["fs"], z["dist"])]
            A = pd.DataFrame(rows, columns=["d", "snr", "tp"]).dropna(); A["s_t"] = s_t; A["id"] = r["id"]
            if np.isfinite(s_t) and len(A):
                out.update(n_infra=len(A), n_cover=int((A.d <= COVER_KM).sum()),
                           fire=float(DS.fires(A, 0.0).iloc[0]) if len(A) >= 3 else 0.0,
                           q=float(np.mean([DS.fires(A, s).iloc[0] for s in DS.SHIFT_S])) if len(A) >= 3 else 0.0,
                           n_coh=int(((A.snr >= I.DET_DB) & ((A.tp - A.s_t - A.d / I.C_AIR).abs() <= I.RULE_S)).sum()))
    m = os.path.join(F.W, "wave_multi", f"{r['id']}.npz")
    if os.path.exists(m):
        out.update(F.multi_features(np.load(m, allow_pickle=True), F.VOLC["Rainier"]))
    return out


def test():
    from multiprocessing import Pool
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    rng = np.random.default_rng(SEED)
    R = pd.read_csv(os.path.join(D, "pop.csv"))
    with Pool(16) as pool:
        X = pd.DataFrame(pool.map(_one, R.to_dict("records"), chunksize=20))
    X = R.merge(X, on="id")
    X = X[X.fire.notna() & (X.n_infra >= 3)].reset_index(drop=True)
    lt = pd.to_datetime(X.t0, utc=True, format="ISO8601").dt.tz_convert(TZ)
    X["month"], X["year"], X["day"] = lt.dt.month, lt.dt.year, lt.dt.floor("D")
    X["late"] = X.month.isin([8, 9, 10]).astype(float)
    X["mb"] = pd.cut(X.mag, [-9, 0, 0.5, 1.0, 9], labels=["<0", "0-0.5", "0.5-1.0", ">=1.0"]).astype(str)
    X.to_csv(os.path.join(D, "events.csv"), index=False)
    dcode, dn = pd.factorize(X.day)
    boots = [np.repeat(np.arange(len(X)), np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode]) for _ in range(NB)]
    res = dict(n=len(X), labels=X.label.value_counts().to_dict())

    ex = X.fire - X.q
    b = [ex.iloc[i].mean() for i in boots]
    res["H1"] = dict(fire=round(float(X.fire.mean()), 4), shifted=round(float(X.q.mean()), 4), excess=round(float(ex.mean()), 4),
                     ci=np.round(np.percentile(b, [2.5, 97.5]), 4).tolist(), n_fire=int(X.fire.sum()))
    res["H1"]["pass"] = bool(res["H1"]["ci"][0] > 0)
    print("H1", res["H1"], flush=True)

    for g in ["mb", "label", "year", "month"]:
        t = X.groupby(g).agg(n=("id", "size"), fire=("fire", "mean"), shifted=("q", "mean"), cover=("n_cover", "mean"))
        res[g] = t.round(4).to_dict("index"); print(g, t.round(3).to_dict("index"), flush=True)

    cols = ["mag", "n_cover", "late"]
    Z = X.dropna(subset=["mag"])
    def coef(Y):
        m = LogisticRegression(C=1e4, max_iter=2000).fit((Y[cols] - Z[cols].mean()) / Z[cols].std(), Y.fire)
        return m.coef_[0]
    c0 = coef(Z); cb = np.array([coef(Z.iloc[np.clip(i, 0, len(Z) - 1)]) for i in boots[:200] if Z.iloc[np.clip(i, 0, len(Z) - 1)].fire.nunique() == 2])
    res["H2"] = dict(coef=dict(zip(cols, np.round(c0, 3).tolist())), late_ci=np.round(np.percentile(cb[:, 2], [2.5, 97.5]), 3).tolist(),
                     fire_late=round(float(Z[Z.late == 1].fire.mean()), 4), fire_other=round(float(Z[Z.late == 0].fire.mean()), 4))
    res["H2"]["pass"] = bool(res["H2"]["late_ci"][0] > 0)
    print("H2", res["H2"], flush=True)

    # H3: heard vs silent, magnitude-matched (each heard quake vs the silent quakes in its 0.25-magnitude bin)
    Y = X[X.M_centroid_shift_km.notna() & X.mag.notna()].copy(); Y["mq"] = (Y.mag / 0.25).round()
    feats = [c for c in F.MULTI_FEATURES if c in Y]
    def matched_auc(Y, c):
        num = den = 0.0
        for _, g in Y.groupby("mq"):
            h, s = g[g.fire == 1][c].dropna().to_numpy(), g[g.fire == 0][c].dropna().to_numpy()
            if len(h) and len(s):
                num += ((h[:, None] > s[None]).sum() + 0.5 * (h[:, None] == s[None]).sum()); den += len(h) * len(s)
        return num / den if den else np.nan
    yd, yn = pd.factorize(Y.day)
    yb = [np.repeat(np.arange(len(Y)), np.bincount(rng.integers(len(yn), size=len(yn)), minlength=len(yn))[yd]) for _ in range(200)]
    h3 = {}
    for c in feats:
        a = matched_auc(Y, c); bb = [matched_auc(Y.iloc[i], c) for i in yb]
        h3[c] = dict(auc=round(float(a), 3), ci=np.round(np.nanpercentile(bb, [2.5, 97.5]), 3).tolist())
    res["H3"] = dict(n_heard=int(Y.fire.sum()), n=len(Y), features=h3, pass_=bool(h3["M_centroid_shift_km"]["ci"][0] > 0.5))
    print("H3", res["H3"], flush=True)
    json.dump(res, open(os.path.join(D, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["pop", "fetch_infra", "fetch_multi", "test"]); a = ap.parse_args()
    dict(pop=pop, fetch_infra=fetch_infra, fetch_multi=fetch_multi, test=test)[a.step]()
