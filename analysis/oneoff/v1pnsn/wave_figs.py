import pickle, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.signal import hilbert, spectrogram
R0 = "/home/ak287/pnw_seismic_event_detection"
OUT = f"{R0}/dashboard/book/figures/v1_px_what"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
PX, SU, BLAST = "#1baf7a", "#2a78d6", "#0b0b0b"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
FS = 100; PRE, POST = 20, 60
GRP = [("A", "Summit px (v1)", "v1 px, ≤ 5 km of the summit", PX), ("D", "Small summit su (v1)", "same station count as the px", SU), ("B", "PNSN explosions", "analyst-confirmed blasts", BLAST)]
def proc(w):
    x = w["x"]; env = np.convolve(np.abs(hilbert(x)), np.ones(FS) / FS, "same")
    p = int(np.argmax(env[:150 * FS])); pk = env[p]; noise = np.percentile(env, 10); th = max(0.2 * pk, 2 * noise)
    on = p
    while on > 0 and env[on] > th: on -= 1
    en = p
    while en < len(env) - 1 and env[en] > th: en += 1
    seg = x[max(on - FS, 0):en + FS]; A = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))); f = np.fft.rfftfreq(len(seg), 1 / FS)
    fi = np.log10(A[(f >= 10) & (f <= 20)].mean() / A[(f >= 1) & (f <= 5)].mean())
    F = np.linspace(1, 20, 191); spec = np.interp(F, f, A); spec /= spec.max()
    e = np.full((PRE + POST) * FS, np.nan); lo = p - PRE * FS; s0 = max(lo, 0); seg_e = env[s0:p + POST * FS]
    e[s0 - lo:s0 - lo + len(seg_e)] = seg_e / pk
    return dict(id=w["id"], sta=w["sta"], dist=w["dist"], t=pd.Timestamp(w["t"]), snr=pk / noise, dur=(en - on) / FS, rise=(p - on) / FS, fi=fi, p=p, x=x, env=e, spec=spec, F=F)
D = {}
for g, *_ in GRP:
    W = pickle.load(open(f"{R0}/data/px_review/wave_{g}.pkl", "rb"))
    D[g] = [r for r in map(proc, W) if r["snr"] >= 5]
    print(g, len(D[g]), "dur med", np.median([r["dur"] for r in D[g]]), "fi med", np.median([r["fi"] for r in D[g]]))

def pick(rows, k=2):
    md, mf = np.median([r["dur"] for r in rows]), np.median([r["fi"] for r in rows])
    sd, sf = np.std([r["dur"] for r in rows]), np.std([r["fi"] for r in rows])
    good = [r for r in rows if r["snr"] >= 12 and r["p"] - PRE * FS >= 0 and r["p"] + POST * FS <= len(r["x"])]
    good.sort(key=lambda r: ((r["dur"] - md) / sd) ** 2 + ((r["fi"] - mf) / sf) ** 2)
    out = []
    for r in good:
        if all(r["id"] != o["id"] for o in out): out.append(r)
        if len(out) == k: break
    return out

# ---------- slide A: examples ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.04, 0.955, "Summit px look like small surface events at the same stations", fontsize=21, fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.895, "Two typical events per group: vertical-component waveform (1–20 Hz) and its spectrogram, time from the envelope peak", fontsize=14, color=INK2, va="top")
t = np.arange(-PRE * FS, POST * FS) / FS
for j, (g, name, sub, col) in enumerate(GRP):
    ex = pick(D[g])
    x0 = 0.06 + j * 0.315; w = 0.27
    fig.text(x0, 0.855, name, fontsize=16, fontweight="bold", color=col, va="top"); fig.text(x0, 0.818, sub, fontsize=11.5, color=INK2, va="top")
    for k, r in enumerate(ex):
        y_w = 0.615 - k * 0.345; y_s = y_w - 0.14
        seg = r["x"][r["p"] - PRE * FS:r["p"] + POST * FS]; seg = seg / np.abs(seg).max()
        a = fig.add_axes([x0, y_w, w, 0.13]); a.plot(t, seg, color=col, lw=0.5); a.set_xlim(-PRE, POST); a.set_ylim(-1.05, 1.05); a.set_yticks([]); a.set_xticks([])
        for s_ in ("left", "bottom"): a.spines[s_].set_visible(False)
        a.text(POST, 1.02, f"{r['sta']} · {r['dist']:.0f} km · {r['t'].strftime('%Y-%m-%d')}", ha="right", va="bottom", fontsize=10.5, color=INK2)
        f, tt, S = spectrogram(r["x"][max(r["p"] - PRE * FS - 128, 0):r["p"] + POST * FS + 128], fs=FS, nperseg=256, noverlap=236)
        tt = tt - (PRE + 1.28); m = (f >= 1) & (f <= 20); Sd = 10 * np.log10(S[m] + 1e-30); Sd -= Sd.max()
        b = fig.add_axes([x0, y_s, w, 0.135]); b.pcolormesh(tt, f[m], Sd, vmin=-45, vmax=0, cmap="viridis", shading="auto", rasterized=True)
        b.set_xlim(-PRE, POST); b.set_ylim(1, 20); b.set_yticks([5, 10, 15, 20]); b.tick_params(labelsize=10.5)
        if j == 0: b.set_ylabel("Hz", fontsize=11)
        if k == 1: b.set_xlabel("seconds from the envelope peak", fontsize=11.5)
        else: b.set_xticklabels([])
fig.text(0.04, 0.008, "Each panel: one station of one event, the most typical of its group (closest to the median duration and frequency index, SNR ≥ 12).\n"
         "Spectrogram: 2.56 s windows, dB from each event's maximum. Blasts are recorded ~36 km away (separate P arrival, longer coda) and summit events ~3 km away, so px vs su\nis the fair comparison.", fontsize=10, color=MUTED, va="bottom")
fig.savefig(f"{OUT}/3a_waveform_examples.png"); plt.close(fig)

# ---------- slide B: all events ----------
for g, *_ in GRP:
    D[g] = [r for r in D[g] if 10 <= r["snr"] <= 40]
    for r in D[g]:
        fl = 1 / r["snr"]; r["env"] = np.clip((r["env"] - fl) / (1 - fl), 1e-3, None)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.04, 0.955, "Matched on signal strength, summit px and small su look the same", fontsize=21, fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.895, "Signal-to-noise 10–40 only, noise floor removed. Top: one row per event, by duration. Bottom: group medians.", fontsize=14, color=INK2, va="top")
cm = {g: matplotlib.colors.LinearSegmentedColormap.from_list(g, ["#ffffff", col]) for g, _, _, col in GRP}
for j, (g, name, sub, col) in enumerate(GRP):
    rows = sorted(D[g], key=lambda r: r["dur"])
    M = np.array([r["env"] for r in rows])
    a = fig.add_axes([0.06 + j * 0.315, 0.52, 0.27, 0.3])
    a.imshow(np.nan_to_num(M, nan=0), aspect="auto", cmap=cm[g], vmin=0, vmax=1, extent=(-PRE, POST, len(rows), 0), interpolation="nearest")
    a.set_title(f"{name} · {len(rows)} events", loc="left", fontsize=13.5, color=col, fontweight="bold")
    a.set_xlabel("s from peak", fontsize=11); a.tick_params(labelsize=10.5)
    if j == 0: a.set_ylabel("events (sorted by duration)", fontsize=11)
e_ax = fig.add_axes([0.07, 0.15, 0.39, 0.25]); s_ax = fig.add_axes([0.57, 0.15, 0.39, 0.25])
te = np.arange(-PRE * FS, POST * FS) / FS
for g, name, sub, col in GRP:
    M = np.array([r["env"] for r in D[g]]); q = np.nanpercentile(M, [25, 50, 75], axis=0)
    e_ax.fill_between(te, q[0], q[2], color=col, alpha=0.12, lw=0); e_ax.plot(te, q[1], color=col, lw=2.2, label=name)
    S = np.array([r["spec"] for r in D[g]]); F = D[g][0]["F"]; qs = np.percentile(S, [25, 50, 75], axis=0)
    s_ax.fill_between(F, qs[0], qs[2], color=col, alpha=0.12, lw=0); s_ax.plot(F, qs[1], color=col, lw=2.2)
e_ax.set_xlim(-10, 40); e_ax.set_yscale("log"); e_ax.set_ylim(0.01, 1.1); e_ax.set_xlabel("seconds from the envelope peak"); e_ax.set_ylabel("above noise, / peak")
e_ax.set_title("Median envelope (band: middle half)", loc="left", fontsize=13.5, color=INK)
e_ax.legend(frameon=False, fontsize=11, loc="upper right")
s_ax.set_xlim(1, 20); s_ax.set_xlabel("frequency (Hz)"); s_ax.set_ylabel("amplitude / max"); s_ax.set_title("Median amplitude spectrum", loc="left", fontsize=13.5, color=INK)
for ax in (e_ax, s_ax): ax.grid(color=GRID, lw=0.8)
fig.text(0.04, 0.012, f"SNR 10–40 subset of the box-plot events ({len(D['A'])} px, {len(D['D'])} su, {len(D['B'])} blasts; median SNR 19, 19, 17). Blasts differ as a source 36 km away should:\n"
         "a P arrival before the peak, a slower decay and a lower spectral peak (~2.3 Hz vs 3–4 Hz).", fontsize=10.5, color=MUTED, va="bottom")
fig.savefig(f"{OUT}/3b_waveform_all.png"); plt.close(fig)
print("ok")
