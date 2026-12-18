"""Physics-based rockfall vs snow-avalanche features (2 Dec 2026). A rockfall is a series of hard, elastic impacts (short
contact time -> discrete high-frequency bursts, HF early), a snow avalanche a flow that slides along the ground and moves
km (emergent, the HF grows as it nears a station, the peak reaches stations at different times). Three features test it,
on the full-network windows of full_network_features.py (W/full_net/wave_multi, 12 min from t0 - 120 s, every station
within MULTI_KM):

  impacts    nearest 3 stations with 2-8 Hz SNR >= SNR_NEAR dB, event window = 1-20 Hz 1-s RMS above max(2x noise, 10% of the
             peak) around the peak in t0 - 30 .. t0 + 240 s, dips <= 5 s bridged. 5-20 Hz envelope in 0.25-s RMS vs its 4-s running mean:
               imp_rate     peaks >= IMP_K x the running mean and >= 3x the HF noise, >= 0.5 s apart, per 10 s of event
               imp_spiky    95th percentile of log10(short / running mean) inside the event window
               imp_frac     share of the event HF energy within +-0.5 s of those peaks
             (median over the 3 stations; *_n1 / *_n2 = nearest and second-nearest alone -> repeatability)
  moveout    stations with 2-8 Hz SNR >= SNR_MIN dB (>= MIN_MV): peak time (t0 - 30 .. t0 + 240 s) of the 3-s smoothed 2-8 Hz envelope minus R/V_KMS,
             fit t = a + s (x . u) over NAZ directions u (station positions x from the event location, s >= 0)
               mv_r2        best R^2;  mv_excess = mv_r2 - median of the same best R^2 with peak times shuffled over
                            stations (N_PERM); mv_p = share of shuffles >= mv_r2;  mv_speed = 1/s (m/s, if s > 0)
               mv_spread    IQR of the corrected peak times (s)
               mv_excess_odd / _even   the same on alternating stations by distance (when >= MIN_MV each)
  spectral   same 3 stations; LF 1-4 Hz and HF 6-16 Hz 1-s RMS envelopes, 3-s smoothed, over the event window:
               sp_dt        (t_peak HF - t_peak LF) / event duration (rockfall: HF first, < 0)
               sp_fi_drop   FI(first quarter) - FI(last half), FI = log10(HF/LF) (rockfall: HF fades, > 0)
               sp_fi_slope  Theil-Sen slope of FI over normalised time where LF >= 25% of its peak
             (median over the 3 stations; *_n1 / *_n2 as above)
Test (references rockfall vs snow avalanche, plus ice fall / debris flow medians; source episode = same day):
  AUC (rockfall = 1) with a 95% episode bootstrap, leave-one-episode-out logistic AUC per family and all together, with
  and without the full-network source duration dur0_full (the current best, AUC 0.82 for avalanche); the confounder
  check on the ref-matched catalog su (Spearman with nearest distance, M, snr3, n_sta: a source feature should not
  follow them) and nearest vs second-nearest station repeatability there.
  hf       impacts again in 5-20, 10-40 and 20-45 Hz (100-Hz stations only), with the band SNR -> hf_feats.parquet, hf_result.json
  PS_OUT=/data/wsd01/ak287/source/epoch OMP_NUM_THREADS=2 ~/miniconda3/envs/surface/bin/python src/source/physics_features.py feats|test|hf
Out: /data/wsd01/ak287/source/epoch/physics/ (feats.parquet, result.json, hf_feats.parquet, hf_result.json)
"""
import os, sys, json, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.signal as ss
from scipy.stats import spearmanr, theilslopes

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
import full_network_features as FN                             # noqa: E402
F = P.F

O = os.path.join(P.W, "physics")
SNR_MIN, SNR_NEAR, MIN_MV, V_KMS = 10.0, 15.0, 5, 2.0
SEARCH = (F.LONG_PRE - 30, F.LONG_PRE + 240)                  # peaks searched t0 - 30 .. t0 + 240 s
IMP_K, NAZ, N_PERM, SEED = 2.0, 72, 200, 0
PK_FRAC, GAP_S = 0.1, 5
IMP = ["imp_rate", "imp_spiky", "imp_frac"]
MV = ["mv_r2", "mv_excess", "mv_p", "mv_speed", "mv_spread"]
SP = ["sp_dt", "sp_fi_drop", "sp_fi_slope"]
FAM = dict(impacts=IMP, moveout=["mv_excess", "mv_spread"], spectral=SP)


def _bp(x, fs, lo, hi):
    return ss.sosfiltfilt(ss.butter(4, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x)


def _env(x, fs, w):
    """RMS in w-s windows, w/2 step -> (envelope, step in s)."""
    n = max(int(w * fs), 1); k = max(n // 2, 1)
    c = np.cumsum(np.r_[0, x ** 2]); i = np.arange(0, len(x) - n, k)
    return np.sqrt((c[i + n] - c[i]) / n), k / fs


def _smooth(e, n):
    return np.convolve(e, np.ones(n) / n, mode="same") if n > 1 else e


def _window(x, fs):
    """event window (s from the trace start) at one station: 1-20 Hz 1-s RMS above max(2x noise, PK_FRAC x peak) around
    its peak in SEARCH, bridging dips of <= GAP_S s (rock sequences such as Nisqually 2011 otherwise run for minutes)."""
    e = F._rms(_bp(x, fs, 1, 20), fs); i0, i1 = int(SEARCH[0]), int(SEARCH[1])
    nz = np.median(e[:i0]); ip = i0 + int(np.argmax(e[i0:i1])); on = e > max(2 * nz, PK_FRAC * e[ip])
    a = b = ip
    while a > i0 and on[max(a - GAP_S, i0):a].any():
        a -= 1
        while a > i0 and not on[a]:
            a -= 1
    while b < len(e) - 1 and on[b + 1:b + 1 + GAP_S].any():
        b += 1
        while b < len(e) - 1 and not on[b]:
            b += 1
    return float(a), float(b + F.RMS_W)


def _impacts(x, fs, a, b, band=(5, 20)):
    h = _bp(x, fs, *band); e, dt = _env(h, fs, 0.25)
    m = _smooth(e, int(round(4 / dt))); i0 = int((F.LONG_PRE - 30) / dt)
    nz = np.median(e[:i0]); ia, ib = int(a / dt), int(b / dt)
    s, mm = e[ia:ib], m[ia:ib]
    if len(s) < int(4 / dt):
        return None
    pk = ss.find_peaks(s, distance=max(int(0.5 / dt), 1))[0]
    pk = pk[(s[pk] >= IMP_K * mm[pk]) & (s[pk] >= 3 * nz)]
    near = np.zeros(len(s), bool)
    for p in pk:
        near[max(p - int(0.5 / dt), 0):p + int(0.5 / dt) + 1] = True
    return dict(imp_rate=10 * len(pk) / (b - a), imp_spiky=float(np.percentile(np.log10(s / np.maximum(mm, 1e-30)), 95)),
                imp_frac=float((s[near] ** 2).sum() / (s ** 2).sum()))


def _spectral(x, fs, a, b):
    l, _ = _env(_bp(x, fs, 1, 4), fs, 1.0); h, dt = _env(_bp(x, fs, 6, 16), fs, 1.0)
    l, h = _smooth(l, int(round(3 / dt))), _smooth(h, int(round(3 / dt)))
    ia, ib = int(a / dt), int(b / dt); l, h = l[ia:ib], h[ia:ib]
    if len(l) < 8:
        return None
    n = len(l); fi = np.log10(np.maximum(h, 1e-30) / np.maximum(l, 1e-30)); u = np.arange(n) / n
    ok = l >= 0.25 * l.max()
    return dict(sp_dt=float((np.argmax(h) - np.argmax(l)) / n),
                sp_fi_drop=float(fi[: max(n // 4, 1)].mean() - fi[n // 2:].mean()),
                sp_fi_slope=float(theilslopes(fi[ok], u[ok])[0]) if ok.sum() >= 4 else np.nan)


def _moveout(T, rng):
    """T: rows x, y (km from the event), R, t_peak. Best linear moving-source fit over directions."""
    tc = (T.t_peak - T.R / V_KMS).to_numpy(); X = T[["x", "y"]].to_numpy()
    az = np.radians(np.arange(NAZ) * 360 / NAZ); U = np.c_[np.sin(az), np.cos(az)]
    P_ = X @ U.T                                               # stations x directions

    def best(t):
        pc = P_ - P_.mean(0); tt = t - t.mean()
        s = (pc * tt[:, None]).sum(0) / np.maximum((pc ** 2).sum(0), 1e-9)
        s = np.maximum(s, 0)
        r2 = 1 - ((tt[:, None] - pc * s) ** 2).sum(0) / max((tt ** 2).sum(), 1e-9)
        j = int(np.argmax(r2)); return r2[j], s[j]
    r2, s = best(tc)
    null = np.array([best(rng.permutation(tc))[0] for _ in range(N_PERM)])
    return dict(mv_r2=float(r2), mv_excess=float(r2 - np.median(null)), mv_p=float((null >= r2).mean()),
                mv_speed=float(1000 / s) if s > 1e-3 else np.nan, mv_spread=float(np.subtract(*np.percentile(tc, [75, 25]))))


def _event(arg):
    eid, la, lo = arg
    warnings.filterwarnings("ignore")
    p = os.path.join(FN.W, "wave_multi", f"{eid}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True); rng = np.random.default_rng(SEED)
    k = 111.32 * np.cos(np.radians(P.SUMMIT[0])); rows = []
    for x, fs, sta, sla, slo in zip(z["data"], z["fs"], z["stations"], z["lat"], z["lon"]):
        x = ss.detrend(np.asarray(x, np.float64)); fs = float(fs)
        if not np.isfinite(x).all() or np.ptp(x) == 0:
            continue
        e, dt = _env(_bp(x, fs, 2, 8), fs, 1.0); e = _smooth(e, 3); i0, i1 = int(SEARCH[0] / dt), int(SEARCH[1] / dt)
        nz = np.median(e[:i0]); ip = i0 + int(np.argmax(e[i0:i1]))
        snr = 20 * np.log10(e[ip] / max(nz, 1e-30))
        xe, yn = (slo - lo) * k, (sla - la) * 110.57
        rows.append(dict(sta=str(sta), x=xe, y=yn, R=max(np.hypot(xe, yn), P.R_MIN), snr=snr, t_peak=ip * dt, i=len(rows), sig=x, fs=fs))
    if not rows:
        return None
    S = pd.DataFrame(rows).sort_values("R").reset_index(drop=True)
    out = dict(id=eid, n_mv=int((S.snr >= SNR_MIN).sum()))
    near = S[S.snr >= SNR_NEAR].head(3)
    per = []
    for j, r in enumerate(near.itertuples()):
        a, b = _window(r.sig, r.fs)
        d = dict(rank=j, R=r.R, dur=b - a)
        for f in (_impacts, _spectral):
            v = f(r.sig, r.fs, a, b)
            if v:
                d.update(v)
        per.append(d)
    if per:
        Q = pd.DataFrame(per)
        out.update({c: float(Q[c].median()) for c in IMP + SP if c in Q})
        for j, tag in [(0, "n1"), (1, "n2")]:
            if j < len(Q):
                out.update({f"{c}_{tag}": float(Q[c].iloc[j]) for c in IMP + SP if c in Q})
        out["near_R_phys"], out["near_dur"] = float(Q.R.iloc[0]), float(Q.dur.iloc[0])
    M = S[S.snr >= SNR_MIN].reset_index(drop=True)
    if len(M) >= MIN_MV:
        out.update(_moveout(M, rng))
        for h, sub in [("odd", M.iloc[0::2]), ("even", M.iloc[1::2])]:
            if len(sub) >= MIN_MV:
                out[f"mv_excess_{h}"] = _moveout(sub.reset_index(drop=True), rng)["mv_excess"]
    return out


def feats():
    os.makedirs(O, exist_ok=True)
    E = FN.events()
    with Pool(24) as p:
        X = pd.DataFrame([x for x in p.map(_event, list(zip(E.id, E.lat, E.lon)), chunksize=4) if x is not None])
    X = E[["id", "kind", "cls", "t0"]].merge(X, on="id")
    X.to_parquet(os.path.join(O, "feats.parquet"), index=False)
    print(len(X), "events;", X.groupby("kind")[["n_mv"]].median().to_dict(), flush=True)


def _auc_ep(y, x, ep, rng, nb=1000):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(x); y, x, ep = y[ok], x[ok], ep[ok]
    if len(np.unique(y)) < 2:
        return None
    ue = np.unique(ep); idx = {e: np.where(ep == e)[0] for e in ue}; b = []
    for _ in range(nb):
        i = np.concatenate([idx[e] for e in rng.choice(ue, len(ue))])
        if len(np.unique(y[i])) == 2:
            b.append(roc_auc_score(y[i], x[i]))
    return [round(float(roc_auc_score(y, x)), 3)] + np.round(np.percentile(b, [2.5, 97.5]), 3).tolist() + [int(len(y)), int(len(ue))]


def _loeo(R, cols, y, ep):
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    X = R[cols].to_numpy(float); p = np.full(len(y), np.nan)
    for e in np.unique(ep):
        te = ep == e
        if len(np.unique(y[~te])) == 2:
            m = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.3, max_iter=2000, class_weight="balanced"))
            p[te] = m.fit(X[~te], y[~te]).predict_proba(X[te])[:, 1]
    ok = np.isfinite(p)
    return round(float(roc_auc_score(y[ok], p[ok])), 3)


def test():
    rng = np.random.default_rng(SEED)
    X = pd.read_parquet(os.path.join(O, "feats.parquet"))
    D = pd.read_parquet(os.path.join(FN.W, "feats.parquet"), columns=["id", "dur0_full"])
    X = X.merge(D, on="id", how="left")
    allf = IMP + MV + SP + ["dur0_full"]
    res = dict(n=X.groupby("cls").size().to_dict(), coverage={f: X[X.kind == "ref"][f].notna().groupby(X.cls).sum().to_dict() for f in IMP + ["mv_r2"] + SP})
    R = X[X.cls.isin(["rockfall", "snow avalanche"])].reset_index(drop=True)
    y = (R.cls == "rockfall").to_numpy(int); ep = pd.to_datetime(R.t0).dt.strftime("%Y-%m-%d").to_numpy()
    res["auc_rock"] = {f: _auc_ep(y, R[f].to_numpy(float), ep, rng) for f in allf}
    res["medians"] = {f: X[X.kind == "ref"].groupby("cls")[f].median().round(3).to_dict() for f in allf}
    res["mv_significant_p05"] = X[X.kind == "ref"].assign(s=X.mv_p < 0.05).groupby("cls").s.mean().round(2).to_dict()
    res["loeo"] = {k: _loeo(R, v, y, ep) for k, v in FAM.items()}
    res["loeo"]["physics_all"] = _loeo(R, IMP + ["mv_excess", "mv_spread"] + SP, y, ep)
    res["loeo"]["dur0_only"] = _loeo(R, ["dur0_full"], y, ep)
    res["loeo"]["physics+dur0"] = _loeo(R, IMP + ["mv_excess", "mv_spread"] + SP + ["dur0_full"], y, ep)
    Mt = X[X.kind == "matched"].merge(pd.read_csv(os.path.join(FN.RM, "matched.csv"), usecols=["id", "M", "snr3", "near_R", "n_sta"]), on="id", how="left")
    res["confound_matched"] = {f: {c: round(float(spearmanr(Mt[f], Mt[c], nan_policy="omit")[0]), 2) for c in ["near_R", "M", "snr3", "n_sta"]} for f in allf}
    rep = {f: (f"{f}_n1", f"{f}_n2") for f in IMP + SP}
    rep["mv_excess"] = ("mv_excess_odd", "mv_excess_even")
    res["repeat_matched"] = {f: [round(float(spearmanr(Mt[a], Mt[b], nan_policy="omit")[0]), 2), int(Mt[[a, b]].notna().all(1).sum())] for f, (a, b) in rep.items()}
    for k in ["n", "auc_rock", "medians", "mv_significant_p05", "loeo", "confound_matched", "repeat_matched"]:
        print(k, json.dumps(res[k], default=str), flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    print("ALL_DONE")


HF_BANDS = [(5, 20), (10, 40), (20, 45)]
HF_WAVE = os.path.join(FN.W, "wave_multi")                    # impact_catalog.py points it at the catalog windows


def _hf_event(arg):
    """impact features in HF_BANDS at the nearest 3 stations with fs >= 90 Hz and 2-8 Hz SNR >= SNR_NEAR, plus the band SNR
    (dB, 0.25-s envelope peak in the event window over the pre-event median)."""
    eid, la, lo = arg
    warnings.filterwarnings("ignore")
    p = os.path.join(HF_WAVE, f"{eid}.npz")
    if not os.path.exists(p) or not np.isfinite(la):
        return None
    z = np.load(p, allow_pickle=True); k = 111.32 * np.cos(np.radians(P.SUMMIT[0])); rows = []
    for x, fs, sla, slo in zip(z["data"], z["fs"], z["lat"], z["lon"]):
        x = ss.detrend(np.asarray(x, np.float64)); fs = float(fs)
        if fs < 90 or not np.isfinite(x).all() or np.ptp(x) == 0:
            continue
        e, dt = _env(_bp(x, fs, 2, 8), fs, 1.0); e = _smooth(e, 3); i0, i1 = int(SEARCH[0] / dt), int(SEARCH[1] / dt)
        snr = 20 * np.log10(e[i0:i1].max() / max(np.median(e[:i0]), 1e-30))
        if snr >= SNR_NEAR:
            rows.append((np.hypot((slo - lo) * k, (sla - la) * 110.57), x, fs))
    out = dict(id=eid)
    for j, (R, x, fs) in enumerate(sorted(rows, key=lambda r: r[0])[:3]):
        a, b = _window(x, fs); d = dict(R=R)
        for lo_, hi_ in HF_BANDS:
            v = _impacts(x, fs, a, b, (lo_, hi_)) or {}
            e, dt = _env(_bp(x, fs, lo_, hi_), fs, 0.25)
            v["snr"] = 20 * np.log10(e[int(a / dt):int(b / dt)].max() / max(np.median(e[:int(SEARCH[0] / dt)]), 1e-30))
            d.update({f"{c}_{lo_}_{hi_}": v.get(c, np.nan) for c in IMP + ["snr"]})
        out.update({f"{c}_n{j + 1}": v for c, v in d.items()})
    return out if len(out) > 1 else None


def hf():
    """impact counting at higher frequency (2 Dec 2026): does 10-40 / 20-45 Hz resolve the rockfall impacts that 5-20 Hz did not?"""
    rng = np.random.default_rng(SEED)
    E = FN.events()
    with Pool(24) as p:
        X = pd.DataFrame([x for x in p.map(_hf_event, list(zip(E.id, E.lat, E.lon)), chunksize=4) if x is not None])
    X = E[["id", "kind", "cls", "t0"]].merge(X, on="id")
    for b in HF_BANDS:
        for c in IMP + ["snr"]:
            X[f"{c}_{b[0]}_{b[1]}"] = X[[f"{c}_{b[0]}_{b[1]}_n{j}" for j in (1, 2, 3) if f"{c}_{b[0]}_{b[1]}_n{j}" in X]].median(1)
    X.to_parquet(os.path.join(O, "hf_feats.parquet"), index=False)
    R = X[X.cls.isin(["rockfall", "snow avalanche"])].reset_index(drop=True)
    y = (R.cls == "rockfall").to_numpy(int); ep = pd.to_datetime(R.t0).dt.strftime("%Y-%m-%d").to_numpy()
    Mt = X[X.kind == "matched"]; res = {}
    for b in HF_BANDS:
        t = f"{b[0]}_{b[1]}"
        res[t] = dict(snr_med=X[X.kind == "ref"].groupby("cls")[f"snr_{t}_n1"].median().round(1).to_dict(),
                      auc_rock={c: _auc_ep(y, R[f"{c}_{t}"].to_numpy(float), ep, rng) for c in IMP},
                      loeo=_loeo(R, [f"{c}_{t}" for c in IMP], y, ep),
                      medians={c: R.groupby("cls")[f"{c}_{t}"].median().round(3).to_dict() for c in IMP},
                      repeat_n1_n2={c: round(float(spearmanr(Mt[f"{c}_{t}_n1"], Mt[f"{c}_{t}_n2"], nan_policy="omit")[0]), 2) for c in IMP})
        print(t, json.dumps(res[t]), flush=True)
    json.dump(res, open(os.path.join(O, "hf_result.json"), "w"), indent=1)
    print("HF_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["feats", "test", "hf"]); a = ap.parse_args()
    dict(feats=feats, test=test, hf=hf)[a.step]()
