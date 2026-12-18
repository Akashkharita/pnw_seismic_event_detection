"""Forward model: does PhaseNet onset P measure impulsiveness (few large impacts) rather than rise time? (8 Dec 2026)

Two source models (both give the same mean envelope, peaking at Tr):
  amp   impacts spread evenly over 0 ... 4 Tr, impact SIZE follows the envelope (sqrt of t^2 exp(-2t/Tr)): at large N the
        early signal is many tiny overlapping impacts (granular flow whose particles speed up / entrain mass)
  rate  impact SIZE independent of time, impact RATE follows the envelope (gamma times): the first impacts are always a few
        full-size ones whatever N
Synthetic mass movement = sum of N impacts, each impact = an empirical Green's function (EGF): a real high-SNR 3-component
record of a Rainier reference quake (icequake / summit LF) at one station, from 1 s before its first arrival to 25 s after.
Impact times are drawn from a gamma-shaped rate t^2 exp(-2 t / Tr) (rate peaks at Tr = nominal rise time); amplitudes
lognormal (sigma 1), scaled so that the total energy is the same for every N. So N changes ONLY how the same energy is split:
N = 1-30 sparse, separable impacts (fall-like), N = 1000-10000 a dense granular stream (avalanche-like).
Noise: the EGF record's own pre-event noise (-55 ... -10 s), phase-randomised to the full length, scaled to a target SNR
(35 dB, 45 dB, or 'clean' = 90 dB) on the same 1-s 2-20 Hz vertical envelope as pn_wide.py.
EGF variants: 'full' (the quake record incl. its P) and 'noP' (zeroed before the PhaseNet S time - 0.2 s: impacts that
radiate no clear P, closer to a surface force).
Measured exactly as on real data (pn_wide.py): first arrival, peak, rise = peak - first arrival, P max from first - 3 s
to peak + 2 s; PhaseNet 'instance' and 'stead' weights.
EGF selection: 3-comp SNR 35-60 dB, no flat-topped runs (clipping / boxcar glitch), one clean event in the window
(peak within 8 s, no later arrival > 30% of the peak, no one-sample spike), 1 Hz high-pass, and the single EGF at
45 dB must give PhaseNet P >= 0.5 within -1 ... 4 s (the impact has a recognisable P; the test is whether superposition removes it).
Grid: Tr in {1, 3, 8, 20, 50} s x N in {1, 3, 10, 30, 100, 300, 1000, 3000, 10000} x 12 EGFs x 3 draws x 3 SNR x 2 variants.
Test: OLS of P on log10 N and log10 Tr (standardised) per SNR / variant / weight; theory predicts |beta_N| >> |beta_Tr|.
  ~/miniconda3/envs/surface/bin/python src/source/forward_impacts.py
Out: W/audit/forward/{egf.pkl, sims.parquet, result.json}; dashboard/book/figures/su_solid/forward_impacts.png
"""
import os, json, pickle, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import pn3c, pn_wide
warnings.filterwarnings("ignore")
W = pn3c.W; O = f"{W}/audit/forward"; I3 = pn3c.I3; FS = 100.0; PRE = pn3c.PRE; L = int(300 * FS)
TR = [1, 3, 8, 20, 50]; NS = [1, 3, 10, 30, 100, 300, 1000, 3000, 10000]; SNRS = [35, 45, 90]; DRAWS = 3; N_EGF = 12
_E = None
VISUAL_REJECT = {("lf148584", "UW.STAR"): "boxcar-shaped burst with abrupt end (telemetry glitch)",
                 ("lf876374", "UW.RCM"): "single-sample spike at the onset"}      # from the EGF check plot, 8 Dec


def _resample(x, fs):
    from scipy.signal import resample_poly
    from fractions import Fraction
    if fs == FS:
        return x
    f = Fraction(FS / fs).limit_denominator(100); return resample_poly(x, f.numerator, f.denominator, axis=1)


def _ann(data, w):
    import obspy
    st = obspy.Stream([obspy.Trace(data[k].astype(np.float32), header=dict(sampling_rate=FS, channel=f"HH{c}", station="X", network="XX"))
                       for k, c in zip([0, 2, 1], "ZNE")])
    g = {a.stats.channel.split("_")[-1]: a for a in pn3c._model(w).annotate(st)}
    t = g["P"].times() + (g["P"].stats.starttime - st[0].stats.starttime) - PRE
    return t, g["P"].data, g["S"].data


def clipped(x):
    """Flat-topped runs (clipping / telemetry boxcars): >= 4 equal consecutive samples at >= 95% of the component maximum."""
    for c in x:
        a = np.abs(c); hi = a >= 0.95 * a.max(); same = np.r_[False, np.diff(c) == 0] & hi
        run = np.convolve(same.astype(int), np.ones(3, int), "valid")
        if (run >= 3).any():
            return True
    return False


def single_event(g):
    """EGF window is one clean impulsive event: envelope peak within 8 s of the start, nothing after 12 s above 30% of the
    peak, and no one-sample spike (max |z| < 8 x the 99.5th percentile)."""
    e = _env(g[0]); ip = int(np.argmax(e)); z = np.abs(g[0])
    return ip < 9 * FS and e[int(13 * FS):].max() < 0.3 * e[ip] and z.max() < 8 * np.percentile(z, 99.5)


def build_egfs():
    S = pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet")
    V = pd.read_csv(f"{W}/audit/su3d/pn_wide_events.csv")[["id", "c"]]
    q = S.merge(V, on="id").query("c == 'quake' and 35 <= snr_db <= 60").sort_values("snr_db", ascending=False).drop_duplicates("id")
    from scipy.signal import butter, sosfiltfilt
    out = []; rej = dict(clip=0, not_single=0, no_p=0)
    for r in q.itertuples():
        s = np.load(f"{I3}/{r.id}.npz", allow_pickle=True)["sites"][0][r.sta]
        x = _resample(s["data"].astype(float), s["fs"]); x = x - x.mean(1, keepdims=True)
        if (r.id, r.sta) in VISUAL_REJECT:
            continue
        if clipped(x):
            rej["clip"] += 1; continue
        x = sosfiltfilt(butter(4, 1.0, btype="high", fs=FS, output="sos"), x, axis=1)
        tf = pn_wide._times(x[0], FS)
        if tf is None:
            continue
        i0 = int((tf[0] + PRE - 1) * FS); i1 = i0 + int(26 * FS)
        if i1 > x.shape[1]:
            continue
        g = x[:, i0:i1].copy(); tap = np.hanning(int(FS))[: int(FS / 2)]; g[:, -len(tap):] *= tap[::-1]
        if not single_event(g):
            rej["not_single"] += 1; continue
        n = x[:, int((PRE - 55) * FS): int((PRE - 10) * FS)]
        pad = np.zeros((3, L)); pad[:, int(PRE * FS): int(PRE * FS) + g.shape[1]] = g
        nz = _noise(x[:, int((PRE - 55) * FS): int((PRE - 10) * FS)], np.random.default_rng(0)); nz *= _env(pad[0]).max() / np.median(_env(nz[0])[500:5000]) / 10 ** 2.25
        t, P, Sp = _ann(pad + nz, "instance")
        if P[(t >= -1) & (t <= 4)].max() < 0.5:                    # the single impact must carry a P PhaseNet recognises (45 dB)
            rej["no_p"] += 1; continue
        m = (t > 0.5) & (t < 10); ts = float(t[m][np.argmax(Sp[m])]) if m.any() else np.nan
        gn = g.copy()
        if np.isfinite(ts):
            k = int((ts - 0.2 + 1) * FS); gn[:, :k] = 0; ramp = np.hanning(int(0.4 * FS))[: int(0.2 * FS)]; gn[:, k:k + len(ramp)] *= ramp
        out.append(dict(id=r.id, sta=r.sta, snr=float(r.snr_db), ts=ts, full=g, noP=gn, noise=n))
        if len(out) >= N_EGF:
            break
    print("EGF rejected", rej, flush=True); pickle.dump(out, open(f"{O}/egf.pkl", "wb")); return out


def _noise(n, rng):
    out = np.zeros((3, L))
    for k in range(3):
        a = np.abs(np.fft.rfft(n[k] - n[k].mean())); f0 = np.linspace(0, 1, len(a)); f1 = np.linspace(0, 1, L // 2 + 1)
        A = np.interp(f1, f0, a); ph = np.exp(2j * np.pi * rng.random(len(A))); out[k] = np.fft.irfft(A * ph, L)
    return out


def _env(z):
    from scipy.signal import butter, sosfiltfilt, hilbert
    y = sosfiltfilt(butter(4, [2.0, 20.0], btype="band", fs=FS, output="sos"), z)
    return np.convolve(np.abs(hilbert(y)), np.ones(int(FS)) / FS, "same")


def synth(egf, var, N, Tr, snr, seed, model="amp"):
    rng = np.random.default_rng(seed); g = egf[var]
    if model == "rate":                                            # impact SIZE fixed, impact RATE follows the envelope
        t = rng.gamma(3.0, Tr / 2.0, N); a = rng.lognormal(0, 1, N)
    else:                                                          # impacts spread evenly, impact SIZE follows the envelope
        t = rng.uniform(0, 4 * Tr, N); a = np.sqrt(t ** 2 * np.exp(-2 * t / Tr)) * rng.lognormal(0, 1, N)
    a /= np.sqrt((a ** 2).sum())
    imp = np.zeros(L); idx = np.clip((PRE + t) * FS, 0, L - 1).astype(int); np.add.at(imp, idx, a)
    from scipy.signal import fftconvolve
    sig = np.stack([fftconvolve(imp, g[k])[:L] for k in range(3)])
    nz = _noise(egf["noise"], rng); en = np.median(_env(nz[0])[int(5 * FS): int(50 * FS)]); es = _env(sig[0]).max()
    nz *= es / en / 10 ** (snr / 20)
    return sig + nz, float(t.min()), float(a.max())


def one(task):
    global _E
    if _E is None:
        _E = pickle.load(open(f"{O}/egf.pkl", "rb"))
    k, var, N, Tr, snr, d, model = task; e = _E[k]
    x, t0, amax = synth(e, var, N, Tr, snr, hash((k, var, N, Tr, snr, d, model)) % 2 ** 32, model)
    tm = pn_wide._times(x[0], FS)
    if tm is None:
        return None
    tf, tp, s = tm; r = dict(egf=k, model=model, var=var, N=N, Tr=Tr, snr_target=snr, draw=d, snr_db=s, t_first=tf, t_peak=tp, rise=tp - tf, t_first_true=t0, a_max=amax)
    for w in ("instance", "stead"):
        t, P, _ = _ann(x, w); m = (t >= tf - 3) & (t <= tp + 2); r[f"p_{w}"] = float(P[m].max()) if m.any() else np.nan
        m = (t >= tf - 3) & (t <= tf + 5); r[f"pfirst_{w}"] = float(P[m].max()) if m.any() else np.nan
    return r


def analyse(D):
    import statsmodels.api as sm
    res = {}
    for (mo, var, snr), d in D.groupby(["model", "var", "snr_target"]):
        key = f"{mo}|{var}|snr{snr}"; res[key] = {}
        for w in ("instance", "stead"):
            X = pd.DataFrame({"logN": np.log10(d.N), "logTr": np.log10(d.Tr)}); X = (X - X.mean()) / X.std()
            y = d[f"p_{w}"]; m = sm.OLS(y.values, sm.add_constant(X.values)).fit(cov_type="cluster", cov_kwds={"groups": d.egf.values})
            res[key][w] = dict(beta_logN=round(float(m.params[1]), 3), ci_logN=[round(float(v), 3) for v in m.conf_int()[1]],
                               beta_logTr=round(float(m.params[2]), 3), ci_logTr=[round(float(v), 3) for v in m.conf_int()[2]], r2=round(float(m.rsquared), 3),
                               median_P_by_N=d.groupby("N")[f"p_{w}"].median().round(3).to_dict(),
                               median_P_by_Tr=d.groupby("Tr")[f"p_{w}"].median().round(3).to_dict())
        res[key]["grid_instance"] = d.pivot_table(index="Tr", columns="N", values="p_instance", aggfunc="median").round(2).to_dict(orient="index")
        res[key]["median_rise_by_N_Tr"] = d.pivot_table(index="Tr", columns="N", values="rise", aggfunc="median").round(1).to_dict(orient="index")
    return res


def figure(D, res):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    E = pickle.load(open(f"{O}/egf.pkl", "rb"))
    f = plt.figure(figsize=(15, 9), dpi=120); gs = f.add_gridspec(2, 3, hspace=0.35, wspace=0.28)
    for j, N in enumerate((3, 3000)):
        ax = f.add_subplot(gs[0, j]); x, _, _ = synth(E[0], "full", N, 8, 45, 1, "amp")
        t = np.arange(L) / FS - PRE; tf, tp, _ = pn_wide._times(x[0], FS); tt, P, _ = _ann(x, "instance")
        ax.plot(t, x[0] / np.abs(x[0]).max(), color="#2f8f8f" if N > 100 else "#8a5a2b", lw=0.4)
        ax.plot(tt, P - 2.2, color="#d03b3b", lw=1); ax.axvline(tf, color="#52514e", lw=0.8, ls="--"); ax.axvline(tp, color="#52514e", lw=0.8, ls=":")
        ax.set_xlim(-20, 60); ax.set_yticks([]); ax.set_xlabel("s"); ax.spines[["top", "right", "left"]].set_visible(False)
        ax.set_title(f"N = {N} impacts, Tr = 8 s, 45 dB  (red: PhaseNet P, max {P[(tt >= tf - 3) & (tt <= tp + 2)].max():.2f})", fontsize=9, loc="left")
    ax = f.add_subplot(gs[0, 2]); d = D[(D.model == "amp") & (D["var"] == "full") & (D.snr_target == 45)]
    g = d.pivot_table(index="Tr", columns="N", values="p_instance", aggfunc="median")
    im = ax.imshow(g.values, origin="lower", cmap="viridis", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(g.columns))); ax.set_xticklabels(g.columns, fontsize=7); ax.set_yticks(range(len(g.index))); ax.set_yticklabels(g.index)
    ax.set_xlabel("number of impacts N (same total energy)"); ax.set_ylabel("nominal rise Tr (s)"); f.colorbar(im, ax=ax, label="median P")
    for i in range(g.shape[0]):
        for k in range(g.shape[1]):
            ax.text(k, i, f"{g.values[i, k]:.2f}", ha="center", va="center", fontsize=6.5, color="white" if g.values[i, k] < 0.5 else "black")
    ax.set_title("impact size grows with the envelope ('amp'), full EGF, 45 dB", fontsize=9, loc="left")
    for j, (mo, var) in enumerate((("amp", "full"), ("rate", "full"))):
        ax = f.add_subplot(gs[1, j])
        for snr, ls in zip(SNRS, (":", "--", "-")):
            for Tr, c in zip(TR, plt.cm.copper(np.linspace(0.1, 0.9, len(TR)))):
                m = D[(D.model == mo) & (D["var"] == var) & (D.snr_target == snr) & (D.Tr == Tr)].groupby("N").p_instance.median()
                ax.plot(m.index, m.values, ls=ls, color=c, lw=1.2, label=f"Tr {Tr} s" if snr == 90 else None)
        ax.set_xscale("log"); ax.set_ylim(0, 1); ax.set_xlabel("number of impacts N"); ax.set_ylabel("median P (instance)")
        b = res[f"{mo}|{var}|snr45"]["instance"]
        ax.set_title(f"{'impact SIZE' if mo == 'amp' else 'impact RATE'} follows envelope\nlines = Tr; dotted 35 dB, dashed 45 dB, solid clean", fontsize=9, loc="left")
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.legend(frameon=False, fontsize=7)
    ax = f.add_subplot(gs[1, 2]); R = pd.read_csv(f"{W}/audit/theory/events.csv"); Sw = pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet").query("snr_db >= 15")
    Sw = Sw.assign(rise=Sw.t_peak - Sw.t_first).groupby("id").rise.median().rename("rise_m").reset_index(); R = R.merge(Sw, on="id")
    d = D[(D.model == "amp") & (D["var"] == "full") & (D.snr_target == 45)]
    sc = ax.scatter(np.log10(d.rise.clip(lower=0.3)), d.p_instance, c=np.log10(d.N), cmap="cividis", s=4, alpha=0.35)
    for c, col in {"quake": "#5b6fd6", "fall": "#8a5a2b", "avalanche": "#2f8f8f"}.items():
        r = R[R.c == c]; ax.scatter(np.log10(r.rise_m.clip(lower=0.3)), r.p_wide, s=30, c=col, edgecolors="white", lw=0.6, label=c)
    f.colorbar(sc, ax=ax, label="log10 N (synthetic)"); ax.set_xlabel("log10 measured rise (s, first arrival to peak)"); ax.set_ylabel("P"); ax.legend(frameon=False, fontsize=8)
    ax.set_title("synthetics (dots, colour = N) vs real references", fontsize=9, loc="left"); ax.spines[["top", "right"]].set_visible(False)
    f.savefig(os.path.join(os.path.dirname(__file__), "..", "..", "dashboard", "book", "figures", "su_solid", "forward_impacts.png"))


def main():
    os.makedirs(O, exist_ok=True)
    E = pickle.load(open(f"{O}/egf.pkl", "rb")) if os.path.exists(f"{O}/egf.pkl") else build_egfs()
    print(len(E), "EGFs", [(e["id"], e["sta"], round(e["snr"]), round(e["ts"], 2)) for e in E], flush=True)
    p = f"{O}/sims.parquet"
    if not os.path.exists(p):
        tasks = [(k, v, N, Tr, s, d, mo) for k in range(len(E)) for v in ("full", "noP") for N in NS for Tr in TR for s in SNRS for d in range(DRAWS) for mo in ("amp", "rate")]
        print(len(tasks), "simulations", flush=True)
        with Pool(16) as pool:
            pd.DataFrame([r for r in pool.imap_unordered(one, tasks, chunksize=8) if r]).to_parquet(p, index=False)
    D = pd.read_parquet(p); res = analyse(D); res["n_sims"] = int(len(D))
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str)
    for k in res:
        if "|" in k:
            print(k, {w: {x: res[k][w][x] for x in ("beta_logN", "ci_logN", "beta_logTr", "ci_logTr", "r2")} for w in ("instance", "stead")}, flush=True)
    figure(D, res); print("FORWARD_DONE", flush=True)


if __name__ == "__main__":
    main()
