"""Envelope template matching: can known snow avalanches find other avalanches by the shape of their multi-station
envelopes? (Waveform cross-correlation cannot: avalanche signals are many random impacts, their phases do not repeat.)

  env    per event and station: vertical record / sensitivity, 2-8 Hz, 2-s RMS every 1 s (feasibility._rms), log10,
         from t0 - 30 s to t0 + 270 s (T = 300 s); references (refs_used.csv) and the clustering sample su (cluster_v3)
  test   similarity of two events = max over a common lag (|lag| <= LAG s) of the mean over their common stations
         (>= MIN_COMMON) of the correlation of their envelopes. Two versions:
           shape  each station's envelope standardised on its own: duration, build-up and relative timing
           amp    envelopes relative to the event's own network mean: also which stations are louder (location)
         Leave-one-episode-out: a query is never compared with references within EPISODE_D days of it (any class).
         Per query class (snow avalanche, rockfall, ice fall): template score of every reference = max similarity to
         the query-class references outside its episode; AUC of that score, class vs each other class and vs all
         others; p from shuffling class labels between episodes (N_PERM). Nearest-neighbour class shares for each query.
  scan   the avalanche template score (shape and amp) for every sample su; share above the score that keeps 50% of
         the avalanche references, by calendar month (avalanches should come in winter and spring)
  ~/miniconda3/envs/surface/bin/python src/source/envelope_templates.py env|test|scan
Out: W/templates/ (env_refs.npz, env_sample.npz, test.json, scan.json, scan.parquet)
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import path_site as P                                          # noqa: E402
F = P.F
O = os.path.join(P.W, "templates")
PRE, T, LAG, MIN_COMMON, NFFT = 30, 300, 60, 3, 1024
EPISODE_D, N_PERM, SEED = 14, 200, 0
QUERY = ["snow avalanche", "rockfall", "ice fall"]


def _env(p):
    try:
        z = np.load(p, allow_pickle=True)
    except Exception:
        return None
    out = {}
    for x, fs, ns, sc in zip(z["data"], z["fs"], z["stations"], z["scale"]):
        x = np.asarray(x, np.float64); fs = float(fs)
        if len(x) < (F.LONG_PRE + T) * fs or not np.isfinite(x).all() or np.allclose(x, 0) or not (np.isfinite(sc) and sc > 0) or fs < 20:
            continue
        e = F._rms(ss.sosfiltfilt(ss.butter(4, [2, 8], "bandpass", fs=fs, output="sos"), ss.detrend(x)), fs) / sc
        i0 = int(F.LONG_PRE - PRE); e = e[i0:i0 + T]
        if len(e) == T and np.all(e > 0):
            out[str(ns)] = np.log10(e).astype(np.float32)
    return os.path.basename(p)[:-4], out


def env():
    os.makedirs(O, exist_ok=True)
    R = pd.read_csv(os.path.join(P.W, "refs_used.csv"))
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"), columns=["id", "t0"])
    for name, files in [("refs", [os.path.join(w, f"{i}.npz") for i, w in zip(R.id, R.wdir)]),
                        ("sample", [os.path.join(P.CL, "wave_multi", f"{i}.npz") for i in S.id])]:
        with Pool(16) as pool:
            res = [r for r in pool.imap(_env, files, chunksize=20) if r and r[1]]
        sta = sorted({s for _, d in res for s in d})
        E = np.full((len(res), len(sta), T), np.nan, np.float32); si = {s: k for k, s in enumerate(sta)}
        for i, (_, d) in enumerate(res):
            for s, v in d.items():
                E[i, si[s]] = v
        np.savez_compressed(os.path.join(O, f"env_{name}.npz"), E=E, ids=np.array([r[0] for r in res]), stations=np.array(sta))
        print(name, E.shape, flush=True)


def prep(E, mode):
    """Zero-padded spectra per event and station, and a mask of stations present."""
    m = np.isfinite(E).all(-1)
    X = np.where(np.isfinite(E), E, 0.0).astype(np.float64)
    if mode == "shape":
        mu = np.where(m[..., None], X, np.nan); X = (X - np.nanmean(mu, -1, keepdims=True)) / (np.nanstd(mu, -1, keepdims=True) + 1e-9)
    else:
        mu = np.nanmean(np.where(m[..., None], X, np.nan), axis=(1, 2), keepdims=True)
        sd = np.nanstd(np.where(m[..., None], X, np.nan), axis=(1, 2), keepdims=True)
        X = (X - mu) / (sd + 1e-9)
    X = np.where(m[..., None], X, 0.0)
    return np.fft.rfft(X, NFFT, axis=-1), m


def sim_one(Fq, mq, Fb, mb):
    """Similarity of one query (stations x freq) to many events (n x stations x freq)."""
    common = mq[None] & mb                                       # n x S
    xc = np.fft.irfft(Fq[None] * np.conj(Fb), NFFT, axis=-1)       # n x S x NFFT; lag k at index k (and NFFT-k for -k)
    xc = np.concatenate([xc[..., -LAG:], xc[..., :LAG + 1]], -1) / T
    xc = np.where(common[..., None], xc, 0.0).sum(1) / np.maximum(common.sum(1), 1)[:, None]
    s = xc.max(-1); s[common.sum(1) < MIN_COMMON] = np.nan
    return s


def sim_matrix(Fa, ma, Fb, mb):
    return np.array([sim_one(Fa[i], ma[i], Fb, mb) for i in range(len(Fa))])


def episodes(t):
    from source_tests import chain
    return chain(t, EPISODE_D)


def auc(a, b):
    from source_tests import auc as A
    return A(np.asarray(a), np.asarray(b)) if len(a) and len(b) else np.nan


def test():
    rng = np.random.default_rng(SEED)
    Z = np.load(os.path.join(O, "env_refs.npz")); R = pd.read_csv(os.path.join(P.W, "refs_used.csv")).set_index("id").loc[Z["ids"]].reset_index()
    ep = episodes(R.t0.to_numpy()); cls = R.cls.to_numpy()
    out = dict(n=R.cls.value_counts().to_dict(), episodes={c: int(len(set(ep[cls == c]))) for c in np.unique(cls)})
    for mode in ["shape", "amp"]:
        Fz, m = prep(Z["E"], mode)
        Sm = sim_matrix(Fz, m, Fz, m)
        Sm[ep[:, None] == ep[None, :]] = np.nan                    # never within the same 14-day episode
        out[mode] = {}
        for q in QUERY:
            tq = cls == q
            score = np.nanmax(np.where(tq[None, :], Sm, np.nan), 1)   # best match to a query-class template
            ok = np.isfinite(score)
            r = dict(auc_vs={c: round(auc(score[ok & tq], score[ok & (cls == c)]), 3) for c in np.unique(cls) if c != q})
            r["auc_all"] = round(auc(score[ok & tq], score[ok & ~tq]), 3)
            uep = np.unique(ep); null = []
            for _ in range(N_PERM):                                  # shuffle the class label of whole episodes
                lab = dict(zip(uep, rng.permutation([cls[ep == e][0] for e in uep])))
                c2 = np.array([lab[e] for e in ep]); t2 = c2 == q
                s2 = np.nanmax(np.where(t2[None, :], Sm, np.nan), 1); o2 = np.isfinite(s2)
                null.append(auc(s2[o2 & t2], s2[o2 & ~t2]))
            r["p_all"] = float((np.array(null) >= r["auc_all"] - 1e-12).mean())
            nn = {}
            for i in np.where(tq)[0]:
                j = np.argsort(-np.nan_to_num(Sm[i], nan=-9))[:5]; nn[R.id[i]] = [cls[k] for k in j if np.isfinite(Sm[i, k])]
            r["top1_same"] = round(float(np.mean([v[0] == q for v in nn.values() if v])), 3)
            r["top5_same"] = round(float(np.mean([np.mean([c == q for c in v]) for v in nn.values() if v])), 3)
            base = (cls == q).sum() / len(cls)
            r["base_rate"] = round(float(base), 3); r["nn"] = nn
            r["score_by_class"] = {c: [round(float(np.nanpercentile(score[cls == c], p)), 3) for p in (25, 50, 75)] for c in np.unique(cls)}
            out[mode][q] = r
            print(f"[{mode}] {q}: AUC vs all {r['auc_all']} (p {r['p_all']:.3f}), top1 same {r['top1_same']}, top5 same {r['top5_same']} (base {base:.2f}); vs", r["auc_vs"], flush=True)
    json.dump(out, open(os.path.join(O, "test.json"), "w"), indent=1)
    print("TEST_DONE")


def scan():
    Z = np.load(os.path.join(O, "env_refs.npz")); R = pd.read_csv(os.path.join(P.W, "refs_used.csv")).set_index("id").loc[Z["ids"]].reset_index()
    Y = np.load(os.path.join(O, "env_sample.npz")); S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"), columns=["id", "t0"]).set_index("id").loc[Y["ids"]].reset_index()
    sta = sorted(set(Z["stations"]) | set(Y["stations"]))
    def align(E, s):
        A = np.full((E.shape[0], len(sta), T), np.nan, np.float32); idx = [sta.index(x) for x in s]; A[:, idx] = E; return A
    ER, ES = align(Z["E"], list(Z["stations"])), align(Y["E"], list(Y["stations"]))
    out = {}; D = S[["id", "t0"]].copy()
    mo = pd.to_datetime(D.t0, utc=True, format="ISO8601").dt.tz_convert("America/Los_Angeles").dt.month.to_numpy()
    for mode in ["shape", "amp"]:
        Fr, mr = prep(ER, mode); SC = {q: np.full(len(D), np.nan) for q in QUERY}
        for a in range(0, len(D), 1000):                               # sample spectra in chunks (memory)
            Fs, ms = prep(ES[a:a + 1000], mode)
            for q in QUERY:
                tq = (R.cls == q).to_numpy()
                SC[q][a:a + 1000] = np.nanmax(sim_matrix(Fs, ms, Fr[tq], mr[tq]), 1)
        for q in QUERY:
            sc = SC[q]; D[f"{mode}_{q}"] = sc
            refs = json.load(open(os.path.join(O, "test.json")))[mode][q]["score_by_class"][q]
            thr = refs[1]                                            # median score of the class's own references
            hi = sc > thr
            out[f"{mode}_{q}"] = dict(threshold=thr, share=round(float(np.nanmean(hi)), 4),
                                      by_month={int(k): round(float(np.nanmean(hi[mo == k])), 4) for k in range(1, 13)})
            print(mode, q, "share above", thr, round(float(np.nanmean(hi)), 4), "by month", out[f"{mode}_{q}"]["by_month"], flush=True)
    D.to_parquet(os.path.join(O, "scan.parquet"), index=False)
    json.dump(out, open(os.path.join(O, "scan.json"), "w"), indent=1)
    print("SCAN_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["env", "test", "scan"]); a = ap.parse_args()
    {"env": env, "test": test, "scan": scan}[a.step]()
