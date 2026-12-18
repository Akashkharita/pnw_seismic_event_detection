"""Does the 2025 Rainier OptoDAS record the heard su, and does it track local weather? (10 Dec 2026)

DAS: /data/wsd02/mora_2025_optodas_todasway/continuous, 2025-07-11..08-13, 10 Hz, 302 channels every ~102 m
(0-30.7 km), strain rate = data / header sensitivities. No channel coordinates in the files.

1. Event visibility. Groups: heard su (heard_profile fire == 1), silent su (fire == 0, sens >= 0.5; two per heard su,
   nearest in standardised M and distance from the summit), catalog quakes M >= 1 (positive control), 100 random
   times >= 3 min from any catalog event (noise control). Per event: -60..+120 s, 1-4.5 Hz bandpass. Main metric coh:
   per-channel 2 s envelope / its noise median (-60..-5 s), median over channels at each time, peak in -5..+60 s in
   dB (traffic lights only a few channels at a time, so the median ignores it). Also p90 of per-channel rms SNR.
   "Visible" = coh above the 95th percentile of the random times. Instrument glitches (a spike on >= 85% of the
   channels at once, peak <= 2.5 s) are dropped from every group.
2. Environment. One minute every 10 min: per-channel log rms 1-4.5 Hz and 0.1-1 Hz, and mean strain rate (slow,
   thermal). Hourly medians over channels against ERA5 hourly (summit grid point: temperature, its 1-h change, gusts,
   precipitation), raw and after removing the hour-of-day mean (traffic / daily cycle). Then DAS noise at heard-su
   hours vs all hours. This is the fiber's surroundings, not the source area.
  ~/miniconda3/envs/surface/bin/python src/subtype/das_check.py
Out: /data/wsd01/ak287/subtype/das_check/{events.csv, chan_snr.npz, env_hourly.csv, summary.txt, das_snr.png, rs_*.png}
"""
import os, json, warnings
import numpy as np, pandas as pd, h5py
from scipy.signal import butter, sosfiltfilt
from scipy.stats import mannwhitneyu, spearmanr
warnings.filterwarnings("ignore")

DAS = "/data/wsd02/mora_2025_optodas_todasway/continuous"
O = "/data/wsd01/ak287/subtype/das_check"
T0, T1 = pd.Timestamp("2025-07-11", tz="UTC"), pd.Timestamp("2025-08-14", tz="UTC")
FS = 10.0
RNG = np.random.default_rng(0)
SOS_HF = butter(4, [1.0, 4.5], "bandpass", fs=FS, output="sos")
SOS_LF = butter(4, [0.1, 1.0], "bandpass", fs=FS, output="sos")
OUT = []


def say(s=""):
    print(s, flush=True); OUT.append(s)


_IDX = {}


def index():
    """All file start times (epoch s, from the HHMMSS name; second offset varies by day) and paths, sorted."""
    if "t" not in _IDX:
        ts, fs = [], []
        for d in sorted(os.listdir(DAS)):
            day = pd.Timestamp(d, tz="UTC").timestamp()
            for n in os.listdir(os.path.join(DAS, d, "10Hz")):
                if n.endswith(".hdf5"):
                    ts.append(day + int(n[:2]) * 3600 + int(n[2:4]) * 60 + int(n[4:6])); fs.append(os.path.join(DAS, d, "10Hz", n))
        o = np.argsort(ts); _IDX["t"] = np.array(ts)[o]; _IDX["f"] = np.array(fs)[o]
    return _IDX["t"], _IDX["f"]


def read(t, a, b):
    """Strain rate (n, 302) from t + a to t + b s (UTC Timestamp) and times rel. t; None if a file is missing."""
    T, F = index(); s0 = t.timestamp() + a; s1 = t.timestamp() + b
    i0 = np.searchsorted(T, s0, "right") - 1; i1 = np.searchsorted(T, s1, "left")
    if i0 < 0 or i1 > len(T) or np.any(np.diff(T[i0:i1]) > 10.5) or T[i1 - 1] + 10 < s1:
        return None, None
    xs, ts = [], []
    for k in range(i0, i1):
        with h5py.File(F[k]) as f:
            x = f["data"][()] / f["header/sensitivities"][()].ravel()[0]; st = f["header/time"][()]
        xs.append(x); ts.append(st + np.arange(len(x)) / FS)
    x = np.concatenate(xs); tt = np.concatenate(ts) - t.timestamp()
    m = (tt >= a) & (tt < b)
    return tt[m], x[m]


def snr(t):
    """Per-channel SNR (dB) and the coherent metric: per-channel 2 s envelope / its noise median, median over
    channels at each time (robust to local traffic on a few channels); coh = peak in -5..+60 s over the noise median."""
    tt, x = read(t, -60, 120)
    if x is None or len(x) < 1700:
        return None, np.nan, np.nan, np.nan, np.nan
    y = sosfiltfilt(SOS_HF, x - x.mean(0), axis=0)
    n = (tt >= -60) & (tt < -5); s = (tt >= 0) & (tt < 60)
    r = 20 * np.log10(np.sqrt((y[s] ** 2).mean(0)) / (np.sqrt((y[n] ** 2).mean(0)) + 1e-30))
    e = np.apply_along_axis(lambda v: np.convolve(v, np.ones(20) / 20, "same"), 0, np.abs(y[:, 1:]))
    e = e / (np.median(e[n], 0) + 1e-30); m = np.median(e, 1); w = (tt >= -5) & (tt < 60)
    ip = np.argmax(np.where(w, m, -1)); base = np.median(m[n]); half = base + (m[ip] - base) / 2
    dur = ((m > half) & (tt >= -5) & (tt < 90)).sum() / FS; frac = float((e[ip] > 2).mean())
    return r, 20 * np.log10(m[ip] / base), tt[ip], dur, frac


def events():
    H = pd.read_parquet("/data/wsd01/ak287/subtype/infra_scan/heard_profile/events.parquet")
    H["t"] = pd.to_datetime(H.t, utc=True); H = H[(H.t >= T0 + pd.Timedelta(minutes=2)) & (H.t < T1 - pd.Timedelta(minutes=3))]
    fired = H[H.fire == 1].copy(); fired["group"] = "heard su"
    pool = H[(H.fire == 0) & (H.sens >= 0.5)].dropna(subset=["M", "d_summit_km"]).copy()
    Z = lambda d: np.c_[(d.M - H.M.mean()) / H.M.std(), (d.d_summit_km - H.d_summit_km.mean()) / H.d_summit_km.std()]
    zp, used = Z(pool), set()
    pick = []
    for z in Z(fired.fillna({"M": H.M.median(), "d_summit_km": H.d_summit_km.median()})):
        dd = ((zp - z) ** 2).sum(1); order = np.argsort(dd)
        got = [i for i in order if i not in used][:2]; used.update(got); pick += got
    silent = pool.iloc[pick].copy(); silent["group"] = "silent su"
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "label", "M", "d_summit_km"])
    C["t"] = pd.to_datetime(C.t_onset, utc=True); C = C[(C.t >= T0) & (C.t < T1)]
    q = C[(C.label == "eq") & (C.M >= 1.0) & (C.t >= T0 + pd.Timedelta(minutes=2)) & (C.t < T1 - pd.Timedelta(minutes=3))].copy()
    q["group"] = "quake M>=1"
    ct = C.t.astype("int64").to_numpy() / 1e9; rt = []
    while len(rt) < 100:
        r = T0.timestamp() + 120 + RNG.uniform(0, (T1 - T0).total_seconds() - 400)
        if np.min(np.abs(ct - r)) > 180:
            rt.append(r)
    rnd = pd.DataFrame(dict(id=[f"rand{i}" for i in range(100)], t=pd.to_datetime(rt, unit="s", utc=True), group="random"))
    cols = ["id", "t", "group", "M", "d_summit_km", "sens", "s_db"]
    return pd.concat([d.reindex(columns=cols) for d in [fired, silent, q, rnd]], ignore_index=True)


def boot_med(v, B=2000):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    m = [np.median(RNG.choice(v, len(v))) for _ in range(B)]
    return np.median(v), *np.percentile(m, [2.5, 97.5])


def part1():
    E = events(); S, CO, TP, DU, FR = [], [], [], [], []
    for i, r in E.iterrows():
        s, c, tp, du, fr = snr(r.t); S.append(s if s is not None else np.full(302, np.nan)); CO.append(c); TP.append(tp); DU.append(du); FR.append(fr)
    E["coh"] = CO; E["t_pk"] = TP; E["pk_dur"] = DU; E["pk_frac"] = FR
    E["glitch"] = (E.pk_frac >= 0.85) & (E.pk_dur <= 2.5)     # instrument glitch: every channel at once, one smoothing length long
    S = np.array(S); S[:, 0] = np.nan                     # channel 0 is a dead/saturated end channel
    E["p90"] = np.nanpercentile(S, 90, axis=1); E["n6"] = (S > 6).sum(1); E["med"] = np.nanmedian(S, 1)
    E["best_ch"] = np.nanargmax(np.where(np.isfinite(S), S, -99), 1)
    say("== 1. Event visibility on DAS (1-4.5 Hz) ==")
    say("instrument glitches (>= 85% of channels at once, peak <= 2.5 s; dropped): " + ", ".join(f"{g} {E[E.group == g].glitch.sum()}/{(E.group == g).sum()}" for g in E.group.unique()))
    E = E[np.isfinite(E.coh) & ~E.glitch].copy()
    thr = np.percentile(E.loc[E.group == "random", "coh"], 95); E["visible"] = E.coh > thr
    thr90 = np.percentile(E.loc[E.group == "random", "p90"], 95); E["visible_p90"] = E.p90 > thr90
    E.to_csv(os.path.join(O, "events.csv"), index=False)
    np.savez_compressed(os.path.join(O, "chan_snr.npz"), snr=S, ids=E.id.reindex(range(len(S))).to_numpy(dtype=str))
    say("coh = peak of the channel-median normalised envelope (dB over noise; robust to traffic); p90 = 90th pct of per-channel SNR")
    say(f"visible threshold (random p95): coh {thr:.2f} dB, p90 {thr90:.2f} dB")
    for g in ["heard su", "silent su", "quake M>=1", "random"]:
        d = E[E.group == g]; m, lo, hi = boot_med(d.coh); m2, lo2, hi2 = boot_med(d.p90)
        say(f"  {g:11s} n {len(d):3d}  coh median {m:5.2f} [{lo:.2f}, {hi:.2f}] visible {d.visible.sum()}/{len(d)}  |  p90 median {m2:5.2f} [{lo2:.2f}, {hi2:.2f}] visible {d.visible_p90.sum()}/{len(d)}")
    for k in ["coh", "p90"]:
        R = E[E.group == "random"][k]
        say(f"  [{k}] vs random, Mann-Whitney p: " + "; ".join(f"{g} {mannwhitneyu(E[E.group == g][k], R).pvalue:.2g}" for g in ["heard su", "silent su", "quake M>=1"])
            + f"; heard vs silent {mannwhitneyu(E[E.group == 'heard su'][k], E[E.group == 'silent su'][k]).pvalue:.2g}")
    h = E[(E.group == "heard su")].dropna(subset=["M"])
    rho, p = spearmanr(h.M, h.coh); say(f"  heard su: Spearman coh vs M rho {rho:.2f} p {p:.2g} (n {len(h)})")
    h2 = E[E.group.isin(["heard su", "silent su"])].dropna(subset=["M"])
    rho, p = spearmanr(h2.M, h2.coh); say(f"  all su in test: Spearman coh vs M rho {rho:.2f} p {p:.2g}; vs d_summit rho {spearmanr(h2.d_summit_km, h2.coh)[0]:.2f}")
    v = E[(E.group == "heard su") & E.visible]
    say(f"  visible heard su: " + ", ".join(f"{r.id} M{r.M:.2f} coh {r.coh:.1f} pk {r.t_pk:.0f}s" for r in v.itertuples()))
    q = E[(E.group == "quake M>=1")]; rho, p = spearmanr(q.M, q.coh); say(f"  quakes: coh vs M rho {rho:.2f} p {p:.2g}")
    ix = {g: E.index[E.group == g] for g in E.group.unique()}
    say("  channel profile (median SNR over events, 3 km bins; km along fiber):")
    for g in ["heard su", "silent su", "quake M>=1", "random"]:
        prof = np.nanmedian(S[ix[g]], 0); b = [np.nanmedian(prof[j:j + 30]) for j in range(0, 300, 30)]
        say(f"    {g:11s} " + " ".join(f"{v:5.1f}" for v in b))
    for g in ["heard su", "quake M>=1"]:
        vis = E[(E.group == g) & E.visible]
        if len(vis):
            say(f"  {g} visible: best channel km median {np.median(vis.best_ch) * 0.1021:.1f} (IQR {np.percentile(vis.best_ch, 25) * .1021:.1f}-{np.percentile(vis.best_ch, 75) * .1021:.1f})")
    return E, S, thr


def plots(E, S, thr):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    col = {"heard su": "#b45309", "silent su": "#1d4ed8", "quake M>=1": "#15803d", "random": "#6b7280"}
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    for k, (g, c) in enumerate(col.items()):
        v = E[E.group == g].coh; ax[0].scatter(np.full(len(v), k) + RNG.uniform(-.2, .2, len(v)), v, s=14, c=c, alpha=.7)
    ax[0].axhline(thr, c="k", ls="--", lw=.8); ax[0].set_xticks(range(4)); ax[0].set_xticklabels(list(col), rotation=15)
    ax[0].set(ylabel="DAS coherent SNR (dB)", title="Event SNR on the 2025 OptoDAS (1-4.5 Hz)")
    km = np.arange(302) * 0.1021
    for g, c in col.items():
        ax[1].plot(km, np.nanmedian(S[E.index[E.group == g]], 0), c=c, lw=1.2, label=g)
    ax[1].set(xlabel="distance along fiber (km)", ylabel="median channel SNR (dB)", title="Which part of the fiber lights up"); ax[1].legend(frameon=False)
    for g in ["heard su", "silent su"]:
        d = E[E.group == g]; ax[2].scatter(d.M, d.coh, s=16, c=col[g], label=g)
    ax[2].axhline(thr, c="k", ls="--", lw=.8); ax[2].set(xlabel="catalog M", ylabel="DAS coherent SNR (dB)", title="DAS SNR vs size"); ax[2].legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(O, "das_snr.png"), dpi=120); plt.close(fig)
    for g in ["heard su", "quake M>=1"]:
        r = E[E.group == g].sort_values("coh").iloc[-1]
        tt, x = read(r.t, -30, 90); y = sosfiltfilt(SOS_HF, x - x.mean(0), axis=0)
        y = y / (np.percentile(np.abs(y), 99, axis=0) + 1e-30)
        fig, a = plt.subplots(figsize=(9, 6))
        a.imshow(np.clip(y.T, -1, 1), aspect="auto", cmap="seismic", extent=[tt[0], tt[-1], km[-1], 0], vmin=-1, vmax=1)
        a.set(xlabel="s from catalog onset", ylabel="distance along fiber (km)",
              title=f"{g} {r.id}  {r.t:%Y-%m-%d %H:%M:%S} UTC  M {r.M:.2f}  DAS coh {r.coh:.1f} dB")
        fig.tight_layout(); fig.savefig(os.path.join(O, f"rs_{g.split()[0]}.png"), dpi=120); plt.close(fig)


def part2(E):
    rows = []
    t = T0 + pd.Timedelta(seconds=8)
    while t < T1 - pd.Timedelta(minutes=2):
        tt, x = read(t, 0, 60)
        if x is not None and len(x) >= 590:
            x = x[:, 1:]
            hf = np.log10(np.sqrt((sosfiltfilt(SOS_HF, x - x.mean(0), axis=0) ** 2).mean(0)) + 1e-30)
            lf = np.log10(np.sqrt((sosfiltfilt(SOS_LF, x - x.mean(0), axis=0) ** 2).mean(0)) + 1e-30)
            rows.append(dict(t=t, hf=np.median(hf), lf=np.median(lf), slow=np.median(x.mean(0)), slow_abs=np.median(np.abs(x.mean(0))),
                             hf_q=[np.median(hf[j:j + 75]) for j in range(0, 300, 75)]))
        t += pd.Timedelta(minutes=10)
    D = pd.DataFrame(rows); D["hour"] = D.t.dt.floor("h")
    for j in range(4):
        D[f"hf_q{j}"] = D.hf_q.map(lambda v: v[j])
    Hh = D.drop(columns=["t", "hf_q"]).groupby("hour").median()
    j = json.load(open("/data/wsd01/ak287/trends/climate/era5_rainier_hourly.json"))["hourly"]
    W = pd.DataFrame(j); W.index = pd.to_datetime(W.pop("time"), utc=True)
    W["dT"] = W.temperature_2m.diff()
    Hh = Hh.join(W[["temperature_2m", "dT", "wind_gusts_10m", "precipitation"]], how="left")
    Hh["hod"] = Hh.index.tz_convert("America/Los_Angeles").hour
    Hh.to_csv(os.path.join(O, "env_hourly.csv"))
    say("\n== 2. DAS noise vs ERA5 weather (hourly, 34 days; median over channels) ==")
    say(f"hours {len(Hh)}; precip>0.1 mm hours {(Hh.precipitation > 0.1).sum()}")
    A = Hh.copy()
    for c in ["hf", "lf", "slow", "temperature_2m", "dT", "wind_gusts_10m", "precipitation"]:
        A[c] = Hh[c] - Hh.groupby("hod")[c].transform("mean")
    for y in ["hf", "lf", "slow", "slow_abs"]:
        s = []
        for x in ["temperature_2m", "dT", "wind_gusts_10m", "precipitation"]:
            ok = Hh[[x, y]].dropna(); r0 = spearmanr(ok[x], ok[y])[0]
            ok = A[[x, y]].dropna(); r1 = spearmanr(ok[x], ok[y])[0] if y in A else np.nan
            s.append(f"{x} {r0:+.2f} (anom {r1:+.2f})")
        say(f"  DAS {y:8s}: " + "; ".join(s))
    say("  hour-of-day pattern of hf (log10 rms, local): " + " ".join(f"{h}:{v:.2f}" for h, v in Hh.groupby("hod").hf.mean().items() if h % 3 == 0))
    say("  hf by fiber quarter, Spearman with gusts (anom): " + " ".join(f"q{j} {spearmanr(A.dropna(subset=['wind_gusts_10m'])['wind_gusts_10m'], (Hh[f'hf_q{j}'] - Hh.groupby('hod')[f'hf_q{j}'].transform('mean')).reindex(A.dropna(subset=['wind_gusts_10m']).index))[0]:+.2f}" for j in range(4)))
    h = E[E.group == "heard su"].t.dt.floor("h"); h = h[h.isin(A.index)]
    say(f"\n  heard-su hours (n {len(h)}) vs all hours, hour-of-day-removed anomalies (mean, permutation p):")
    for c in ["hf", "lf", "slow", "temperature_2m", "dT", "wind_gusts_10m", "precipitation"]:
        v = A.loc[h, c].dropna(); allv = A[c].dropna().to_numpy()
        null = np.array([RNG.choice(allv, len(v)).mean() for _ in range(5000)])
        p = np.mean(np.abs(null - allv.mean()) >= abs(v.mean() - allv.mean()))
        say(f"    {c:15s} heard {v.mean():+.3f}  all {allv.mean():+.3f}  p {p:.2f}")


def main():
    os.makedirs(O, exist_ok=True)
    E, S, thr = part1(); plots(E, S, thr); part2(E)
    open(os.path.join(O, "summary.txt"), "w").write("\n".join(OUT) + "\n")
    print("DAS_CHECK_DONE")


if __name__ == "__main__":
    main()
