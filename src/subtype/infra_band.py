"""Which infrasound band hears su best? (4 Dec 2026). The detection rule (infrasound.py: per site, the 2-s RMS envelope peak
>= DET_DB over the pre-event median and within RULE_S of seismic peak + d / C_AIR; fires on >= RULE_N sites) uses 1-10 Hz on
one sensor per site. Wind noise is long-period and broadband; another band may hear more real sources for the same false
alarms.

Per band in BANDS, same rule, same seismic peak (1-10 Hz, unchanged):
  scan    all infra-scan su (direct/events.parquet): F (fire rate), Q (fire rate with the expected time shifted by
          Q_SHIFTS s), excess F - Q and the ratio F / Q
  refs    reference rock/ice falls (infrasound.py features.csv, the ones that are sound sources) and quakes (icequake +
          summit LF, mostly silent): fire rate at shift 0 and shifted; per-site median SNR of the coherent arrivals
A better band hears more rock/ice falls and more scan su (F - Q up) without Q or the quake rate going up.
  ~/miniconda3/envs/surface/bin/python src/subtype/infra_band.py
Out: /data/wsd01/ak287/subtype/infra_scan/band/ (arrivals.parquet, result.json)
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infrasound as I                                         # noqa: E402
import infra_scan as IS                                        # noqa: E402

O = os.path.join(IS.D, "band")
BANDS = [(0.5, 2.0), (1.0, 5.0), (1.0, 10.0), (2.0, 8.0), (3.0, 10.0), (5.0, 15.0), (2.0, 20.0)]
Q_SHIFTS = [100.0, 140.0, 180.0]


def _snr_peak(x, fs, lo, hi, win=2.0):
    """infrasound.snr_and_peak with the band as an argument (same windows)."""
    x = x - np.mean(x)
    if hi >= 0.45 * fs:
        hi = 0.45 * fs
    if hi <= lo:
        return np.nan, np.nan
    y = sosfiltfilt(butter(4, [lo, hi], "band", fs=fs, output="sos"), x)
    n = int(win * fs); e = np.sqrt(np.convolve(y ** 2, np.ones(n) / n, "same"))[::n // 2]
    tt = np.arange(len(e)) * 1.0 - I.F.LONG_PRE
    pre = e[(tt >= -I.F.LONG_PRE + 5) & (tt < -20)]; sig = (tt >= -20) & (tt <= 300)
    if len(pre) < 10 or not sig.any() or not (pre > 0).any():
        return np.nan, np.nan
    k = np.argmax(np.where(sig, e, -1))
    return 20 * np.log10(e[k] / np.median(pre[pre > 0])), tt[k]


def _one(a):
    eid, p, s_t, kind, cls = a
    out = []
    try:
        z = np.load(p, allow_pickle=True)
        if s_t is None:
            if float(z["seis_fs"]) <= 0:
                return out
            _, s_t = I.snr_and_peak(np.asarray(z["seis"], float), float(z["seis_fs"]))
        if not np.isfinite(s_t):
            return out
        for x, fs, d, nm in zip(z["data"], z["fs"], z["dist"], z["stations"]):
            x = np.asarray(x, float); fs = float(fs)
            for lo, hi in BANDS:
                snr, tp = _snr_peak(x, fs, lo, hi)
                out.append((eid, kind, cls, str(nm).split(".")[1], float(d), f"{lo:g}-{hi:g}", float(snr), float(tp), float(s_t)))
    except Exception:
        pass
    return out


def fires(A, shift):
    c = (A.snr >= I.DET_DB) & ((A.tp - A.s_t - A.d / I.C_AIR - shift).abs() <= I.RULE_S)
    g = c.groupby(A.id).agg(["sum", "size"])
    return (g["size"] >= 3) & (g["sum"] >= I.RULE_N)


def main():
    os.makedirs(O, exist_ok=True)
    E = pd.read_parquet(os.path.join(IS.D, "direct", "events.parquet"), columns=["id"])
    jobs = [(i, os.path.join(IS.D, f"{i}.npz"), None, "scan", "su") for i in E.id if os.path.exists(os.path.join(IS.D, f"{i}.npz"))]
    X = pd.read_csv(os.path.join(I.D, "features.csv"))
    for r in X.itertuples():
        p = os.path.join(I.D, f"{r.id}.npz")
        if os.path.exists(p):
            _, s_t = I.seismic_peak(r.id)
            jobs.append((r.id, p, s_t, "ref", r.cls))
    with Pool(32) as pool:
        A = pd.DataFrame([x for y in pool.imap_unordered(_one, jobs, chunksize=20) for x in y],
                         columns=["id", "kind", "cls", "sta", "d", "band", "snr", "tp", "s_t"])
    A.to_parquet(os.path.join(O, "arrivals.parquet"), index=False)
    res = {}
    for b, g in A.groupby("band", sort=False):
        S = g[g.kind == "scan"]; ids = S.id.unique()
        F = fires(S, 0).reindex(ids).fillna(False).mean(); Q = np.mean([fires(S, s).reindex(ids).fillna(False).mean() for s in Q_SHIFTS])
        r = dict(F=round(float(F), 4), Q=round(float(Q), 4), excess=round(float(F - Q), 4), ratio=round(float(F / max(Q, 1e-9)), 1))
        for name, cl in [("rock/ice fall", ["rockfall", "ice fall"]), ("quakes", ["icequake", "summit LF"])]:
            R = g[(g.kind == "ref") & g.cls.isin(cl)]; rid = R.id.unique()
            if len(rid):
                r[name] = dict(n=len(rid), fire=round(float(fires(R, 0).reindex(rid).fillna(False).mean()), 3),
                               shifted=round(float(np.mean([fires(R, s).reindex(rid).fillna(False).mean() for s in Q_SHIFTS])), 3))
        c = S[(S.snr >= I.DET_DB) & ((S.tp - S.s_t - S.d / I.C_AIR).abs() <= I.RULE_S)]
        r["coh_snr_median"] = round(float(c.snr.median()), 1) if len(c) else None
        res[b] = r
        print(b, r, flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1)
    print("BAND_DONE")


if __name__ == "__main__":
    main()
