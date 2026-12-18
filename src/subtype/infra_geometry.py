"""Is the infrasound-fall pattern (S/SW/W flanks, high elevation, near the summit) real, or made by where the arrays are?
The fixed arrays sit mostly south and west of the volcano (Paradise, Longmire, Mowich / Puyallup); north has only CRBN
and north-east none, and a valley source may be shadowed by the mountain.

  pairs   per event x array (infra_scan npz): distance, terrain excess along the straight path (max of DEM terrain above
          the line from the source surface + SRC_H to the array ground + ARR_H, metres; > 0 = the path is blocked),
          array SNR, coherent arrival (the C79 per-array test), pre-event noise relative to the array's median
  model   propagation model: P(array hears the event | the event is an acoustic source). Fitted on leave-one-array-out
          pairs: an array's detection on events that fire on >= RULE_N OTHER arrays, so the source-type mix does not
          enter. Logistic: log10 distance, terrain-excess bins, relative noise, M, array. No sector or elevation term.
  sens    per event: sensitivity = P(>= RULE_N arrays hear it | acoustic source), Poisson-binomial over its arrays
          (fixed arrays only, as fires_fixed, and all arrays, as fires)
  test    by sector, elevation band, distance band and month: fire rate, mean sensitivity, ratio = fire rate / mean
          sensitivity (proportional to the acoustic-source share), fire rate standardised to the overall sensitivity
          quintile x noise quartile x M bin mix, and the fire rate among well-covered events only (sensitivity >= HI_S);
          day-block bootstrap 95% CI
  ~/miniconda3/envs/surface/bin/python src/subtype/infra_geometry.py pairs|test
Out: /data/wsd01/ak287/subtype/infra_scan/geometry/ (pairs.parquet, model.json, events.parquet, test.json)
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "source"))
import infra_scan as IS                                        # noqa: E402
import infrasound as I                                         # noqa: E402
import catalog_infra as CI                                     # noqa: E402
import snow_location as SL                                     # noqa: E402

O = os.path.join(IS.D, "geometry")
SRC_H, ARR_H, NPROF = 20.0, 5.0, 120                           # m above ground at source / array; path samples
EXCESS_BINS = [-1e9, 0, 100, 300, 600, 1e9]                    # m
HI_S, NB, SEED, TZ = 0.5, 200, 0, "America/Los_Angeles"


def _pairs(a):
    i, p = a
    z = np.load(p, allow_pickle=True)
    if float(z["seis_fs"]) <= 0:
        return []
    _, s_t = I.snr_and_peak(np.asarray(z["seis"], float), float(z["seis_fs"]))
    if not np.isfinite(s_t):
        return []
    out = []
    for x, fs, d, nm in zip(z["data"], z["fs"], z["dist"], z["stations"]):
        x = np.asarray(x, float)
        snr, tp = I.snr_and_peak(x, fs)
        e, _ = I.env(x, fs); tt = np.arange(len(e)) - CI.F.LONG_PRE
        pre = e[(tt >= -CI.F.LONG_PRE + 5) & (tt < -20)]
        out.append(dict(id=i, sta=str(nm).split(".")[1], d=float(d), snr=float(snr) if np.isfinite(snr) else np.nan,
                        coh=bool(np.isfinite(snr) and snr >= I.DET_DB and abs(tp - s_t - d / I.C_AIR) <= I.RULE_S),
                        noise=float(np.log10(np.median(pre[pre > 0]))) if (pre > 0).any() else np.nan))
    return out


def excess(P, S):
    """Max terrain height above the straight source-to-array line, metres (interior of the path)."""
    Z = np.load(SL.DEM); f = RegularGridInterpolator((Z["lats"], Z["lons"]), Z["z"], bounds_error=False, fill_value=np.nan)
    st = S.drop_duplicates("sta").set_index("sta")
    la1, lo1 = P.lat.to_numpy(), P.lon.to_numpy(); la2, lo2 = P.sta.map(st.lat).to_numpy(), P.sta.map(st.lon).to_numpy()
    z1 = f(np.c_[la1, lo1]) + SRC_H; z2 = f(np.c_[la2, lo2]) + ARR_H
    u = np.linspace(0.02, 0.98, NPROF)
    out = np.empty(len(P))
    for a in range(0, len(P), 20000):
        s = slice(a, a + 20000)
        la = la1[s, None] + u * (la2[s, None] - la1[s, None]); lo = lo1[s, None] + u * (lo2[s, None] - lo1[s, None])
        terr = f(np.c_[la.ravel(), lo.ravel()]).reshape(la.shape)
        line = z1[s, None] + u * (z2[s, None] - z1[s, None])
        out[s] = np.nanmax(terr - line, 1)
    return np.round(out, 0)


def pairs():
    os.makedirs(O, exist_ok=True)
    R = pd.read_csv(os.path.join(IS.D, "rule.csv"))
    jobs = [(i, os.path.join(IS.D, f"{i}.npz")) for i in R.id]
    with Pool(16) as pool:
        P = pd.DataFrame([r for rs in pool.imap(_pairs, jobs, chunksize=50) for r in rs])
    P = P.merge(R[["id", "lat", "lon", "M", "t_onset"]], on="id")
    S = IS.stations(); fixed = set(S.groupby("sta").start.min().loc[lambda s: s < IS.FIXED_BEFORE].index)
    P["fixed"] = P.sta.isin(fixed)
    P["noise_rel"] = (P.noise - P.groupby("sta").noise.transform("median")).round(3)
    P["excess_m"] = excess(P, S)
    P.drop(columns=["lat", "lon", "t_onset"]).to_parquet(os.path.join(O, "pairs.parquet"), index=False)
    print(len(P), "pairs,", P.id.nunique(), "events; coherent", round(P.coh.mean(), 4), "; blocked (excess > 0)", round((P.excess_m > 0).mean(), 3))
    print(P.assign(eb=pd.cut(P.excess_m, EXCESS_BINS)).groupby("eb", observed=True).coh.agg(["size", "mean"]).round(4).to_string())
    print("PAIRS_DONE")


def design(P, arrays):
    X = pd.DataFrame({"logd": np.log10(P.d.clip(1)), "noise": P.noise_rel.fillna(0).clip(-1.5, 1.5), "M": P.M.clip(0, 3)})
    eb = pd.cut(P.excess_m.fillna(0), EXCESS_BINS, labels=False)
    for k in range(1, len(EXCESS_BINS) - 1):
        X[f"ex{k}"] = (eb == k).astype(float)
    for a in arrays[1:]:
        X[f"a_{a}"] = (P.sta == a).astype(float)
    return X


def poibin_ge(p, n):
    """P(at least n successes) for independent probabilities p."""
    q = np.zeros(len(p) + 1); q[0] = 1.0
    for x in p:
        q[1:] = q[1:] * (1 - x) + q[:-1] * x; q[0] *= (1 - x)
    return float(q[n:].sum())


def model_and_sens(P, R):
    from sklearn.linear_model import LogisticRegression
    arrays = sorted(P.sta.unique())
    n_coh = P.groupby("id").coh.transform("sum")
    L = P[(n_coh - P.coh) >= I.RULE_N]                            # the other arrays alone make it fire
    m = LogisticRegression(C=100, max_iter=2000).fit(design(L, arrays), L.coh)
    coef = dict(zip(design(L.head(2), arrays).columns, np.round(m.coef_[0], 3)))
    P = P.copy(); P["p"] = m.predict_proba(design(P, arrays))[:, 1]
    sens = P.groupby("id").p.apply(lambda v: poibin_ge(v.to_numpy(), I.RULE_N))
    sens_f = P[P.fixed].groupby("id").p.apply(lambda v: poibin_ge(v.to_numpy(), I.RULE_N))
    # calibration of the leave-one-out model on its own pairs, by predicted decile
    Lp = m.predict_proba(design(L, arrays))[:, 1]
    cal = pd.DataFrame({"p": Lp, "y": L.coh.to_numpy()}).assign(b=lambda d: pd.qcut(d.p, 10, labels=False, duplicates="drop")).groupby("b").mean().round(3)
    exc = {f"{EXCESS_BINS[k]:.0f}..{EXCESS_BINS[k + 1]:.0f}": round(float(L.coh[pd.cut(L.excess_m, EXCESS_BINS, labels=False) == k].mean()), 3)
           for k in range(len(EXCESS_BINS) - 1)}
    info = dict(n_fit_pairs=int(len(L)), n_fit_events=int(L.id.nunique()), coef=coef, intercept=round(float(m.intercept_[0]), 3),
                calibration=dict(pred=cal.p.tolist(), obs=cal.y.tolist()), detect_rate_by_excess_fit=exc)
    R = R.copy(); R["sens"] = R.id.map(sens).fillna(0).round(4); R["sens_fixed"] = R.id.map(sens_f).fillna(0).round(4)
    return R, info


def test():
    rng = np.random.default_rng(SEED)
    P = pd.read_parquet(os.path.join(O, "pairs.parquet"))
    R = pd.read_csv(os.path.join(IS.D, "rule.csv"))
    R, info = model_and_sens(P, R)
    print("model", json.dumps(info), flush=True)
    t = pd.to_datetime(R.t_onset, utc=True, format="ISO8601").dt.tz_convert(TZ)
    R["month"], R["day"] = t.dt.month, t.dt.floor("D")
    R["eb"] = pd.cut(R.surf_elev_km, [0, 2.0, 2.5, 3.0, 3.5, 5], labels=["<2.0", "2.0-2.5", "2.5-3.0", "3.0-3.5", ">3.5"]).astype(str)
    R["db"] = pd.cut(R.d_summit_km, [0, 1, 2, 4, 6, 10], labels=["0-1", "1-2", "2-4", "4-6", "6-10"]).astype(str)
    R["nq"] = pd.qcut(R.infra_noise_rel, 4, labels=False); R["mb"] = pd.cut(R.M, [-1, 0.5, 1.0, 1.5, 9], labels=False)
    R["sq"] = pd.qcut(R.sens.rank(method="first"), 5, labels=False)
    R.to_parquet(os.path.join(O, "events.parquet"), index=False)
    W = R.groupby(["sq", "nq", "mb"]).size() / len(R)

    def stats(X):
        out = {}
        for g, Y in X.groupby("grp"):
            r = Y.groupby(["sq", "nq", "mb"]).fires.mean()
            w = W.reindex(r.index).fillna(0)
            hi = Y[Y.sens >= HI_S]
            out[g] = dict(n=len(Y), fire=Y.fires.mean(), sens=Y.sens.mean(), ratio=Y.fires.mean() / max(Y.sens.mean(), 1e-9),
                          std=float((r * w).sum() / w.sum()) if w.sum() else np.nan, n_hi=len(hi), fire_hi=hi.fires.mean() if len(hi) >= 30 else np.nan)
        return out

    days = R.day.to_numpy(); u, inv = np.unique(days, return_inverse=True)
    idx = pd.Series(np.arange(len(R))).groupby(inv).apply(np.array).to_list()
    boots = [np.concatenate([idx[i] for i in rng.integers(len(u), size=len(u))]) for _ in range(NB)]
    out = dict(model=info, n=len(R), mean_sens=round(float(R.sens.mean()), 3), share_hi=round(float((R.sens >= HI_S).mean()), 3),
               corr_sens_fire=round(float(np.corrcoef(R.sens, R.fires)[0, 1]), 3))
    for col in ["sector", "eb", "db", "month"]:
        X = R.assign(grp=R[col].astype(str)); obs = stats(X)
        B = [stats(X.iloc[b]) for b in boots]
        tab = {}
        for g, v in obs.items():
            d = {k: (round(float(x), 4) if isinstance(x, float) else x) for k, x in v.items()}
            for k in ["ratio", "std"]:
                bb = [b[g][k] for b in B if g in b and np.isfinite(b[g][k])]
                d[f"{k}_ci"] = [round(float(np.percentile(bb, 2.5)), 4), round(float(np.percentile(bb, 97.5)), 4)]
            tab[g] = d
        out[col] = tab
        print(col, flush=True)
        for g, d in tab.items():
            print(f"  {g:>8} n {d['n']:5d} fire {d['fire']:.3f} sens {d['sens']:.3f} ratio {d['ratio']:.3f} {d['ratio_ci']} "
                  f"std {d['std']:.3f} {d['std_ci']} hi-sens n {d['n_hi']} fire {d['fire_hi']}", flush=True)
    json.dump(out, open(os.path.join(O, "test.json"), "w"), indent=1, default=float)
    print("TEST_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["pairs", "test"]); a = ap.parse_args()
    {"pairs": pairs, "test": test}[a.step]()
