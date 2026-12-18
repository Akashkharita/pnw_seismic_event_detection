"""Infrasound arrival rule (C79) on every catalog_v3 su since 14 Jul 2020: located, within CAND_KM of the summit,
M >= M_MIN (~28k events), instead of the magnitude-stratified sample of catalog_infra. Events are processed in random
order, so a partial run is an unbiased subsample.

Per event exactly as catalog_infra.fetch_one (one element per infrasound array within 30 km, the top-SNR seismic station
Z, window t0 - 120 s to t0 + 320 s) and the rule of catalog_infra.judge, scored twice:
  fires        >= RULE_N arrays with an arrival within RULE_S of the expected acoustic time, any array
  fires_fixed  the same with only the arrays running since Oct 2020 (FIXED_BEFORE): the infrasound network also grew
               in Sep 2022, so only this version is comparable across years
  patterns     fire rate by month, 3-h local hour, sector, elevation, distance, year (fires_fixed) and weather; raw and
               standardised to the overall infrasound-noise quartile x magnitude mix; rock/ice-fall share from the
               C79 hit and false-alarm rates; day-block bootstrap 95% CI
  ~/miniconda3/envs/surface/bin/python src/subtype/infra_scan.py pop|fetch|rule|patterns
  infra_noise_rel  median over the event's arrays of log10 pre-event infrasound noise minus that array's median (wind)
Out: /data/wsd01/ak287/subtype/infra_scan/ (population.csv, <id>.npz, rule.csv, patterns.json)
"""
import os, sys, argparse, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import catalog_infra as CI                                     # noqa: E402
import infrasound as I                                         # noqa: E402

D = "/data/wsd01/ak287/subtype/infra_scan"
COLS = "/data/wsd01/ak287/source/epoch/catalog_columns.parquet"
AMPS = "/data/wsd01/ak287/catalog_v3/amps_v3.parquet"
CAND_KM, M_MIN, SEED, THREADS = 10.0, 0.0, 0, 8
FIXED_BEFORE = pd.Timestamp("2020-11-01", tz="UTC")


def stations():
    S = pd.read_csv(os.path.join(I.D, "stations.csv"), dtype={"loc": str}, keep_default_na=False)
    S["start"] = pd.to_datetime(S.start, utc=True); S["end"] = pd.to_datetime(S.end, utc=True)
    S["lat"] = S.lat.astype(float); S["lon"] = S.lon.astype(float)
    return S


def pop():
    C = pd.read_parquet(COLS, columns=["id", "t", "lat", "lon", "M", "loc_basis", "loc_ok", "d_summit_km", "sector", "surf_elev_km"])
    C = C[(C.t >= pd.Timestamp(I.T_START, tz="UTC")) & (C.loc_basis == "catalog") & (C.d_summit_km <= CAND_KM) & (C.M >= M_MIN)]
    A = pd.read_parquet(AMPS); A = A[A.id.isin(C.id)]
    top = A.sort_values(["snr_db", "amp", "station"], kind="stable").drop_duplicates("id", keep="last").set_index("id").station
    C["top_station"] = C.id.map(top).fillna("").astype(str)
    C["t_onset"] = C.t.dt.strftime("%Y-%m-%dT%H:%M:%S.%fZ")
    C = C.sample(frac=1, random_state=SEED).drop(columns=["t"])
    C.to_csv(os.path.join(D, "population.csv"), index=False)
    print(len(C), "events; by year", pd.to_datetime(C.t_onset).dt.year.value_counts().sort_index().to_dict())


def fetch():
    import relabel_stream
    relabel_stream.IRIS_LOCK = threading.Semaphore(6)
    CI.D = D                                                       # fetch_one writes <id>.npz into CI.D
    S = stations()
    E = pd.read_csv(os.path.join(D, "population.csv")).to_dict("records")
    print(len(E), "events", flush=True)

    def one(r):
        try:
            return CI.fetch_one(r, S)
        except Exception as ex:
            return "error " + repr(ex)[:100]
    err = 0
    with ThreadPoolExecutor(THREADS) as ex:
        for i, n in enumerate(ex.map(one, E)):
            err += str(n).startswith("error")
            if i % 200 == 0 or str(n).startswith("error"):
                print(f"{pd.Timestamp.now(tz='America/Los_Angeles'):%m-%d %H:%M} {i + 1}/{len(E)} errors {err}: {n}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


def judge(p, fixed):
    z = np.load(p, allow_pickle=True)
    if float(z["seis_fs"]) <= 0:
        return None
    s_db, s_t = I.snr_and_peak(np.asarray(z["seis"], float), float(z["seis_fs"]))
    if not np.isfinite(s_t):
        return None
    coh, fx, noise = [], [], {}
    for x, fs, d, nm in zip(z["data"], z["fs"], z["dist"], z["stations"]):
        x = np.asarray(x, float)
        snr, tp = I.snr_and_peak(x, fs)
        e, _ = I.env(x, fs); tt = np.arange(len(e)) - CI.F.LONG_PRE
        pre = e[(tt >= -CI.F.LONG_PRE + 5) & (tt < -20)]
        if (pre > 0).any():
            noise[str(nm).split(".")[1]] = float(np.log10(np.median(pre[pre > 0])))
        coh.append(bool(np.isfinite(snr) and snr >= I.DET_DB and abs(tp - s_t - d / I.C_AIR) <= I.RULE_S))
        fx.append(str(nm).split(".")[1] in fixed)
    coh, fx = np.array(coh, bool), np.array(fx, bool)
    return dict(s_db=round(s_db, 1), n_infra=len(coh), n_coh=int(coh.sum()), n_fixed=int(fx.sum()), n_coh_fixed=int((coh & fx).sum()),
                fires=bool(len(coh) >= 3 and coh.sum() >= I.RULE_N), fires_fixed=bool(fx.sum() >= 3 and (coh & fx).sum() >= I.RULE_N),
                coh_stations=",".join(str(n).split(".")[1] for n, c in zip(z["stations"], coh) if c), noise=noise)


def _judge(a):
    return a[0], judge(*a[1:])


def rule():
    S = stations(); fixed = set(S.groupby("sta").start.min().loc[lambda s: s < FIXED_BEFORE].index)
    E = pd.read_csv(os.path.join(D, "population.csv"))
    from multiprocessing import Pool
    jobs = [(i, os.path.join(D, f"{i}.npz"), fixed) for i in E.id if os.path.exists(os.path.join(D, f"{i}.npz"))]
    with Pool(16) as pool:
        rows = [dict(id=i, **j) for i, j in pool.imap(_judge, jobs, chunksize=50) if j]
    # infrasound noise of the event relative to each array's own median: median over the event's arrays (wind proxy)
    N = pd.DataFrame([{"id": r["id"], **r.pop("noise")} for r in rows]).set_index("id")
    X = E.merge(pd.DataFrame(rows), on="id")
    X["infra_noise_rel"] = X.id.map((N - N.median()).median(axis=1)).round(3)
    X.to_csv(os.path.join(D, "rule.csv"), index=False)
    print(f"{len(X)} of {len(E)} judged; fires {X.fires.mean():.3f}, fires_fixed {X.fires_fixed[X.n_fixed >= 3].mean():.3f} "
          f"(of {int((X.n_fixed >= 3).sum())} with >= 3 fixed arrays); fixed arrays: {sorted(fixed)}")


H, NH, Q, NQ = 11, 18, 12, 280                                 # C79 rule hits / totals (catalog_infra)


def std_rate(X, group, col="fires", strata=("nq", "mb")):
    """Fire rate per group, standardised to the overall mix of infrasound-noise quartile x magnitude bin."""
    w = X.groupby(list(strata)).size() / len(X)
    out = {}
    for g, Y in X.groupby(group):
        r = Y.groupby(list(strata))[col].mean()
        ww = w.reindex(r.index)
        out[g] = float((r * ww).sum() / ww.sum()) if ww.sum() > 0.5 else np.nan
    return out


def patterns():
    """Where and when the rule fires: raw and noise x magnitude standardised rates, rock/ice-fall share, day bootstrap."""
    import json
    X = pd.read_csv(os.path.join(D, "rule.csv"))
    W = pd.read_parquet(COLS, columns=["id", "t", "after_new_snow", "snow72_p", "rain72_p", "tmax24_p", "wind24_p", "storm_now", "fall_score", "src_cluster"])
    X = X.merge(W, on="id", how="left")
    lt = X.t.dt.tz_convert("America/Los_Angeles")
    X["month"], X["hour3"], X["year"], X["day"] = lt.dt.month, lt.dt.hour // 3, lt.dt.year, lt.dt.floor("D")
    X["nq"] = pd.qcut(X.infra_noise_rel, 4, labels=False); X["mb"] = pd.cut(X.M, [0, 0.25, 0.5, 1.0, 9], right=False, labels=False)
    X["eb"] = pd.cut(X.surf_elev_km, [0, 2.0, 2.5, 3.0, 3.5, 4.5], labels=["<2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", ">3.5"])
    X["db"] = pd.cut(X.d_summit_km, [0, 1, 2, 4, 6, 10], labels=["0-1", "1-2", "2-4", "4-6", "6-10"])
    share = lambda f: max((f - Q / NQ) / (H / NH - Q / NQ), 0.0)
    rng = np.random.default_rng(SEED)
    days = X.day.to_numpy(); u, inv = np.unique(days, return_inverse=True)
    idx = pd.Series(np.arange(len(X))).groupby(inv).apply(np.array).to_list()
    boots = [np.concatenate([idx[i] for i in rng.integers(len(u), size=len(u))]) for _ in range(200)]   # rows, resolved per table

    def table(group, col="fires", sub=None):
        f = (lambda Y: Y) if sub is None else sub
        Y = f(X); obs_raw = Y.groupby(group)[col].mean(); obs_std = std_rate(Y, group, col); n = Y.groupby(group).size()
        B = pd.DataFrame([std_rate(f(X.iloc[b]), group, col) for b in boots])
        return {str(k): dict(n=int(n[k]), fires=int(Y[Y[group] == k][col].sum()), raw=round(float(obs_raw[k]), 4),
                             std=round(float(obs_std.get(k, np.nan)), 4),
                             lo=round(float(B[k].quantile(.025)), 4) if k in B else None, hi=round(float(B[k].quantile(.975)), 4) if k in B else None,
                             rockice_share=round(share(obs_std.get(k, np.nan)), 3))
                for k in n.index if n[k] >= 30}

    out = dict(n=int(len(X)), fires=int(X.fires.sum()), fire_rate=round(float(X.fires.mean()), 4), rockice_share=round(share(X.fires.mean()), 3),
               h=f"{H}/{NH}", q=f"{Q}/{NQ}",
               noise_quartile=X.groupby("nq").fires.mean().round(4).to_dict(), m_bin=X.groupby("mb").fires.mean().round(4).to_dict())
    for g in ["month", "hour3", "sector", "eb", "db"]:
        out[g] = table(g); print(g, {k: (v["raw"], v["std"]) for k, v in out[g].items()}, flush=True)
    fx = lambda Y: Y[Y.n_fixed >= 3]
    out["year_fixed"] = table("year", "fires_fixed", fx); print("year_fixed", {k: (v["raw"], v["std"], v["lo"], v["hi"]) for k, v in out["year_fixed"].items()}, flush=True)
    out["year_any"] = table("year"); print("year_any", {k: v["std"] for k, v in out["year_any"].items()}, flush=True)
    for c, m in [("after_new_snow", X.after_new_snow == True), ("warm", X.tmax24_p > 2 / 3), ("rainy", X.rain72_p > 2 / 3)]:
        X["cond"] = m.astype(int); out[c] = table("cond"); print(c, {k: v["std"] for k, v in out[c].items()}, flush=True)
    # warm-season melt link: within Jun-Oct, warm vs not
    X["cond"] = (X.tmax24_p > 2 / 3).astype(int)
    out["warm_JunOct"] = table("cond", sub=lambda Y: Y[Y.month.isin([6, 7, 8, 9, 10])]); print("warm Jun-Oct", {k: v["std"] for k, v in out["warm_JunOct"].items()}, flush=True)
    S = X[X.fall_score.notna()]
    out["fall_score"] = dict(n=int(len(S)), fired=round(float(S.fall_score[S.fires].mean()), 3) if S.fires.any() else None,
                             not_fired=round(float(S.fall_score[~S.fires].mean()), 3) if len(S) else None)
    json.dump(out, open(os.path.join(D, "patterns.json"), "w"), indent=1, default=str)
    print("PATTERNS_DONE")


if __name__ == "__main__":
    os.makedirs(D, exist_ok=True)
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["pop", "fetch", "rule", "patterns"])
    dict(pop=pop, fetch=fetch, rule=rule, patterns=patterns)[ap.parse_args().step]()
