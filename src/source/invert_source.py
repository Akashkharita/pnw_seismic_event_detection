"""Invert su / reference waveforms for effective source parameters of the impact model (8-9 Dec 2026).

Forward model (forward_impacts.py, C113), generalised: N impacts, each an empirical Green's function (EGF, 12 clean Rainier
LF / icequake 3-comp records; 'full' or without the P phase 'noP'), with
  profile  f(t) = t^a exp(-a t / Tr)      (peaks at Tr; a = shape: small a = long tail)
  model    amp:  impact times uniform over the profile's support, impact SIZE ~ sqrt(f(t))   (granular flow that grows)
           rate: impact SIZE constant, impact RATE ~ f(t)                                    (bursts of full-size impacts)
  sizes    lognormal(0, sigma);  total energy fixed;  noise = the EGF record's own noise, phase-randomised, at a set SNR
Priors (library): log10 N U(0, 4); log10 Tr U(0, 1.8) s; a U(1, 4); sigma U(0.5, 1.5); model, EGF variant 50/50;
EGF uniform over the 12; SNR U(25, 60) dB.
Summary statistics (same code for synthetics and data, vertical + 3-comp PhaseNet at ONE station):
  p_inst, p_stead     PhaseNet P from first arrival - 3 s to peak + 2 s (pn_wide)
  lrise               log10 (peak - first arrival) of the 1-s 2-20 Hz envelope
  ldur25, ldur10      log10 time above 25% / 10% of the peak (10%: also above 2 x noise)
  asym                rise / dur25
  onset2              envelope 2 s after first arrival relative to the peak (dB): how much of the peak is reached at once
  spike               log10 (max 0.1-s envelope / max 1-s envelope)
  lkurt               log10 kurtosis of the 2-20 Hz trace from first arrival to the end of dur25
  lnpk                log10 (1 + number of 0.2-s envelope peaks > 3 x the 5-s running median inside dur10)
  snr                 1-s envelope SNR (dB)
Inference: k-nearest-neighbour ABC (k = 200) on standardised statistics (SNR weighted x3 so posteriors come from
synthetics at the same SNR). Posterior: median and 5-95% of log10 N, log10 Tr, a, sigma; P(amp model).
Steps
  library   40,000 synthetics -> library.parquet
  recovery  2,000 new synthetics inverted against the library: correlation truth vs posterior median, 90% coverage,
            amp-vs-rate AUC, per SNR bin  -> recovery.json
  data      references (env_store; nearest station with SNR >= 25 dB, EGF source events excluded) and su (theory labels:
            fall-like, avalanche-like, mixed with SNR >= 35 dB, plus 600 random quake-like as control) -> data_stats.parquet
  invert    posteriors for the data + class comparisons (AUC per parameter, fall vs avalanche, quake vs MM) + library-distance
            check (is the event inside the synthetic cloud?) -> posteriors.parquet, invert.json
  ~/miniconda3/envs/surface/bin/python src/source/invert_source.py library|recovery|data|invert
Out: W/audit/invert/
"""
import os, sys, json, pickle, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pn3c, pn_wide
import forward_impacts as F
W = pn3c.W; O = f"{W}/audit/invert"; FS = F.FS; PRE = F.PRE; L = F.L
STATS = ["p_inst", "p_stead", "lrise", "ldur25", "ldur10", "asym", "onset2", "spike", "lkurt", "lnpk", "snr"]
PARS = ["logN", "logTr", "a", "sigma"]; K = 200; _E = None


def synth2(egf, var, N, Tr, a, sigma, model, snr, rng):
    g = egf[var]; tmax = min(Tr * (1 + 6 / a), 230.0)
    if model == "rate":
        t = rng.gamma(a + 1, Tr / a, N); t = t[t < 235] if (t < 235).any() else t[:1] * 0 + 1; amp = rng.lognormal(0, sigma, len(t))
    else:
        t = rng.uniform(0, tmax, N); amp = np.sqrt(t ** a * np.exp(-a * t / Tr)) * rng.lognormal(0, sigma, N)
    amp = amp / np.sqrt((amp ** 2).sum() + 1e-30)
    imp = np.zeros(L); idx = np.clip((PRE + t) * FS, 0, L - 1).astype(int); np.add.at(imp, idx, amp)
    from scipy.signal import fftconvolve
    sig = np.stack([fftconvolve(imp, g[k])[:L] for k in range(3)])
    nz = F._noise(egf["noise"], rng); en = np.median(F._env(nz[0])[int(5 * FS): int(50 * FS)]); es = F._env(sig[0]).max()
    return sig + nz * es / en / 10 ** (snr / 20)


def stats(x, fs=FS):
    """Summary statistics of one 3-comp record (rows Z, H1, H2), window t = -PRE ... ; None if no event (SNR < 15 dB)."""
    from scipy.signal import butter, sosfiltfilt, hilbert
    from scipy.stats import kurtosis
    if fs != FS:
        x = F._resample(x, fs)
    x = x - x.mean(1, keepdims=True); z = x[0]; tm = pn_wide._times(z, FS)
    if tm is None:
        return None
    tf, tp, snr = tm
    y = sosfiltfilt(butter(4, [2.0, 20.0], btype="band", fs=FS, output="sos"), z); h = np.abs(hilbert(y)); t = np.arange(len(z)) / FS - PRE
    e1 = np.convolve(h, np.ones(int(FS)) / FS, "same"); e01 = np.convolve(h, np.ones(int(0.1 * FS)) / (0.1 * FS), "same")
    noise = np.median(e1[(t >= -55) & (t < -10)]) + 1e-20; ip = int(np.argmin(np.abs(t - tp))); pk = e1[ip]
    w = (t >= tf - 5) & (t <= tf + 230)
    a25 = np.where(w & (e1 > 0.25 * pk))[0]; a10 = np.where(w & (e1 > max(0.1 * pk, 2 * noise)))[0]
    if len(a25) < 2 or len(a10) < 2:
        return None
    d25 = (a25[-1] - a25[0]) / FS; d10 = (a10[-1] - a10[0]) / FS
    i2 = int(np.argmin(np.abs(t - (tf + 2)))); seg = (t >= tf) & (t <= t[a25[-1]])
    e02 = np.convolve(h, np.ones(int(0.2 * FS)) / (0.2 * FS), "same"); med5 = pd.Series(e02).rolling(int(5 * FS), center=True, min_periods=1).median().values
    s10 = np.zeros(len(t), bool); s10[a10[0]:a10[-1] + 1] = True
    pk02 = (e02[1:-1] > e02[:-2]) & (e02[1:-1] > e02[2:]) & (e02[1:-1] > 3 * med5[1:-1]) & s10[1:-1]
    tt, P, _ = F._ann(x, "instance"); m = (tt >= tf - 3) & (tt <= tp + 2)
    ts, Ps, _ = F._ann(x, "stead"); ms = (ts >= tf - 3) & (ts <= tp + 2)
    return dict(p_inst=float(P[m].max()) if m.any() else np.nan, p_stead=float(Ps[ms].max()) if ms.any() else np.nan,
                lrise=float(np.log10(max(tp - tf, 0.3))), ldur25=float(np.log10(max(d25, 0.3))), ldur10=float(np.log10(max(d10, 0.3))),
                asym=float(max(tp - tf, 0.3) / max(d25, 0.3)), onset2=float(20 * np.log10(e1[i2] / pk + 1e-6)),
                spike=float(np.log10(e01[w].max() / pk)), lkurt=float(np.log10(kurtosis(y[seg], fisher=False) + 1e-3)) if seg.sum() > 10 else np.nan,
                lnpk=float(np.log10(1 + pk02.sum())), snr=float(snr), t_first=float(tf))


def _sim(task):
    global _E
    if _E is None:
        _E = pickle.load(open(f"{F.O}/egf.pkl", "rb"))
    seed = task; rng = np.random.default_rng(seed)
    th = dict(logN=rng.uniform(0, 4), logTr=rng.uniform(0, 1.8), a=rng.uniform(1, 4), sigma=rng.uniform(0.5, 1.5),
              model=str(rng.choice(["amp", "rate"])), var=str(rng.choice(["full", "noP"])), egf=int(rng.integers(0, len(_E))), snr_target=rng.uniform(25, 60))
    x = synth2(_E[th["egf"]], th["var"], int(round(10 ** th["logN"])), 10 ** th["logTr"], th["a"], th["sigma"], th["model"], th["snr_target"], rng)
    s = stats(x)
    return None if s is None else {**th, **s, "seed": seed}


def library(n=40000, seed0=0, out="library.parquet"):
    os.makedirs(O, exist_ok=True)
    with Pool(16) as p:
        R = [r for r in p.imap_unordered(_sim, range(seed0, seed0 + n), chunksize=16) if r]
    pd.DataFrame(R).to_parquet(f"{O}/{out}", index=False); print(len(R), "sims", out, flush=True)


def _std(Lb):
    X = Lb[STATS].copy(); mu = X.mean(); sd = X.std(); wts = pd.Series(1.0, index=STATS); wts["snr"] = 3.0
    return mu, sd, wts


def posterior(Lb, Q, k=K):
    from sklearn.neighbors import NearestNeighbors
    mu, sd, wts = _std(Lb); Lb = Lb.dropna(subset=STATS).reset_index(drop=True)
    Xl = ((Lb[STATS] - mu) / sd * wts).values; Xq = ((Q[STATS].fillna(mu) - mu) / sd * wts).values
    nn = NearestNeighbors(n_neighbors=k).fit(Xl); d, ix = nn.kneighbors(Xq)
    out = pd.DataFrame(index=Q.index)
    for p in PARS:
        v = Lb[p].values[ix]; out[p + "_med"] = np.median(v, 1); out[p + "_lo"] = np.percentile(v, 5, 1); out[p + "_hi"] = np.percentile(v, 95, 1)
    out["p_amp"] = (Lb.model.values[ix] == "amp").mean(1); out["p_noP"] = (Lb["var"].values[ix] == "noP").mean(1); out["nn_dist"] = d[:, 0]
    return out


def recovery():
    Lb = pd.read_parquet(f"{O}/library.parquet")
    if not os.path.exists(f"{O}/test.parquet"):
        library(2000, 10 ** 6, "test.parquet")
    T = pd.read_parquet(f"{O}/test.parquet").dropna(subset=STATS).reset_index(drop=True); Pq = posterior(Lb, T)
    from scipy.stats import spearmanr
    from sklearn.metrics import roc_auc_score
    T["snr_bin"] = pd.cut(T.snr, [0, 35, 45, 100], labels=["<35", "35-45", ">=45"]); res = {"n_lib": int(len(Lb)), "n_test": int(len(T))}
    for b, idx in [("all", T.index)] + [(str(k), g.index) for k, g in T.groupby("snr_bin")]:
        r = {}
        for p in PARS:
            tr = T.loc[idx, p]; md = Pq.loc[idx, p + "_med"]
            r[p] = dict(spearman=round(float(spearmanr(tr, md)[0]), 3), cover90=round(float(((tr >= Pq.loc[idx, p + "_lo"]) & (tr <= Pq.loc[idx, p + "_hi"])).mean()), 3),
                        median_abs_err=round(float(np.median(np.abs(tr - md))), 3), prior_width=round(float(T[p].quantile(.95) - T[p].quantile(.05)), 3),
                        median_post_width=round(float((Pq.loc[idx, p + "_hi"] - Pq.loc[idx, p + "_lo"]).median()), 3))
        r["model_auc"] = round(float(roc_auc_score(T.loc[idx, "model"] == "amp", Pq.loc[idx, "p_amp"])), 3)
        r["var_auc"] = round(float(roc_auc_score(T.loc[idx, "var"] == "noP", Pq.loc[idx, "p_noP"])), 3)
        res[b] = r
    # the question that matters: can the inversion tell 'few separated impacts' from 'dense growing stream' at equal rise?
    few = (T.logN <= 1.5) & (T.logTr >= 1.0); dense = (T.logN >= 2.5) & (T.logTr >= 1.0) & (T.model == "amp")
    sel = few | dense
    res["few_vs_dense_amp_auc_from_logN_med"] = round(float(roc_auc_score(dense[sel], Pq.loc[sel, "logN_med"])), 3)
    res["nn_dist_test_q50_q95"] = [round(float(Pq.nn_dist.quantile(.5)), 3), round(float(Pq.nn_dist.quantile(.95)), 3)]
    json.dump(res, open(f"{O}/recovery.json", "w"), indent=1); print(json.dumps(res, indent=1), flush=True)


def _data1(r):
    p = f"{pn3c.I3}/{r['id']}.npz"
    if not os.path.exists(p):
        return None
    sites = np.load(p, allow_pickle=True)["sites"][0]
    for sta in sorted(sites, key=lambda k: sites[k]["d_km"]):
        s = sites[sta]
        try:
            st = stats(s["data"].astype(float), s["fs"])
        except Exception:
            st = None
        if st is not None and st["snr"] >= 25:
            return {**r, **st, "sta": sta, "d_km": float(s["d_km"])}
    return None


def data():
    E = pickle.load(open(f"{F.O}/egf.pkl", "rb")); egf_ids = {e["id"] for e in E}
    R = pd.read_csv(f"{W}/env_store/events.csv"); R = R[R.group.isin(["icequake", "summit LF", "rockfall", "ice fall", "snow avalanche", "Nisqually 2011", "debris flow"]) & ~R.id.isin(egf_ids)]
    R = R.assign(kind="ref", lab=R.group)[["id", "kind", "lab"]]
    S = pd.read_parquet(f"{W}/audit/theory_labels/labels.parquet")
    A = S[S.label.isin(["fall-like", "avalanche-like", "mass movement (mixed)"])]; Qk = S[(S.label == "quake-like") & (S.snr3c >= 35) & S.P.notna()].sample(600, random_state=0)   # control as in v1 (P_ok is gated since 8 Dec)
    S = pd.concat([A, Qk])[["id", "label"]].rename(columns={"label": "lab"}).assign(kind="su")
    rows = pd.concat([R, S]).to_dict("records")
    with Pool(16) as p:
        D = [d for d in p.map(_data1, rows, chunksize=4) if d]
    pd.DataFrame(D).to_parquet(f"{O}/data_stats.parquet", index=False); print(len(D), "of", len(rows), "events with a station at SNR >= 25", flush=True)


def invert():
    from sklearn.metrics import roc_auc_score
    Lb = pd.read_parquet(f"{O}/library.parquet"); D = pd.read_parquet(f"{O}/data_stats.parquet").reset_index(drop=True)
    Pq = posterior(Lb, D); D = pd.concat([D, Pq], axis=1); D.to_parquet(f"{O}/posteriors.parquet", index=False)
    T = pd.read_parquet(f"{O}/test.parquet").dropna(subset=STATS).reset_index(drop=True); q95 = float(posterior(Lb, T).nn_dist.quantile(0.95))
    D["in_library"] = D.nn_dist <= q95
    cols = [p + "_med" for p in PARS] + ["p_amp", "p_noP"]
    D["cls"] = D.lab.replace({"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche",
                              "quake-like": "su quake-like", "fall-like": "su fall-like", "avalanche-like": "su avalanche-like", "mass movement (mixed)": "su MM mixed"})
    res = dict(n={f"{k}|{c}": int(v) for (k, c), v in D.groupby(["kind", "cls"]).size().items()}, in_library_share=D.groupby("cls").in_library.mean().round(3).to_dict(), nn_dist_test_q95=round(q95, 3),
               medians=D.groupby("cls")[cols + ["snr", "p_inst", "lrise"]].median().round(3).to_dict(orient="index"))
    auc = {}
    for a, b in (("fall", "avalanche"), ("quake", "fall"), ("quake", "avalanche"), ("su fall-like", "su avalanche-like"), ("su quake-like", "su MM mixed")):
        d = D[D.cls.isin([a, b])]
        if d.cls.nunique() == 2:
            y = (d.cls == b).astype(int); auc[f"{a}|{b}"] = {c: round(float(roc_auc_score(y, d[c])), 3) for c in cols}; auc[f"{a}|{b}"]["n"] = [int((y == 0).sum()), int(y.sum())]
    res["auc_second_higher"] = auc
    json.dump(res, open(f"{O}/invert.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["library", "recovery", "data", "invert"]); s = ap.parse_args().step
    {"library": library, "recovery": recovery, "data": data, "invert": invert}[s]()
