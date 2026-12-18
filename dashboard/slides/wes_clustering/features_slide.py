"""One slide PNG: the 7 reduced envelope features used for clustering and scoring (physics_lab), with one real
envelope annotated for the time features and the reference groups + catalog su per feature.
  ~/miniconda3/envs/surface/bin/python dashboard/slides/wes_clustering/features_slide.py
Out: dashboard/slides/wes_clustering/figs/features_slide.png
"""
import os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "figs")
W = "/data/wsd01/ak287/source/epoch"
INK, MUT, GRID, BG = "#13212B", "#75848E", "#D3DDE1", "#FFFFFF"
COL = {"rockfall": "#B2402A", "ice fall": "#D48A00", "snow avalanche": "#0072B2", "icequake": "#75848E", "summit LF": "#1F7A4A"}
NAME = {"rockfall": "rockfall", "ice fall": "ice fall", "snow avalanche": "snow avalanche", "icequake": "REDPy repeaters",
        "summit LF": "summit LF"}
FEATS = [("dur_q_24_r", "Time above ¼ peak\n2–4 Hz", "s", True),
         ("dur_e_bb_r", "Energy duration 5–95%\nbroadband", "s", True),
         ("rise_bb_r", "Rise time\nonset → peak", "s", True),
         ("hf_48_24_r", "High-frequency share\n4–8 vs 2–4 Hz", "dB", False),
         ("hf_816_24_r", "High-frequency share\n8–16 vs 2–4 Hz", "dB", False),
         ("lf_12_24_r", "Low-frequency share\n1–2 vs 2–4 Hz", "dB", False),
         ("evo_816_24_r", "Spectral evolution (8–16/2–4)\nafter − before peak", "dB", False)]
DT = 0.5
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False})


def example(ax, eid="esec335"):
    z = np.load(f"{W}/env_store/{eid}.npz"); t = z["t"]
    ok = [i for i in range(len(z["sta"])) if np.isfinite(z["env"][i]).mean(axis=1).max() > 0.9]
    i = min(ok, key=lambda k: z["d_km"][k])
    E, N = z["env"][i], z["noise"][i]; have = [k for k in range(4) if np.isfinite(E[k]).mean() > 0.9]
    bb = np.sqrt(np.nansum(E[have] ** 2, 0)); nbb = np.sqrt(np.nansum(N[have] ** 2))
    sr = (t >= -30) & (t <= 300); ip = int(np.argmax(np.where(sr, bb, -np.inf))); a = b = ip
    while a > 0 and bb[a - 1] > 2 * nbb:
        a -= 1
    while b < len(bb) - 1 and bb[b + 1] > 2 * nbb:
        b += 1
    seg = bb[a:b + 1]; en = np.clip(seg ** 2 - nbb ** 2, 0, None); c = np.cumsum(en)
    e0, e1 = t[a + np.searchsorted(c, 0.05 * c[-1])], t[a + np.searchsorted(c, 0.95 * c[-1])]
    pk = bb[ip]; s = 1 / pk
    m = (t > t[a] - 25) & (t < t[b] + 25)
    ax.fill_between(t[m], 0, bb[m] * s, color=COL["snow avalanche"], alpha=0.18, lw=0)
    ax.plot(t[m], bb[m] * s, color=COL["snow avalanche"], lw=1.4)
    ax.axhline(2 * nbb * s, color=MUT, ls=":", lw=1); ax.text(t[b] + 24, 2 * nbb * s + 0.02, "2× noise", ha="right", va="bottom", color=MUT, fontsize=9)
    ax.axhline(0.25, color=MUT, ls="--", lw=0.8); ax.text(t[b] + 24, 0.27, "¼ peak", ha="right", va="bottom", color=MUT, fontsize=9)
    def bracket(x0, x1, y, txt):
        ax.annotate("", (x0, y), (x1, y), arrowprops=dict(arrowstyle="<->", color=INK, lw=1))
        ax.text((x0 + x1) / 2, y + 0.03, txt, ha="center", va="bottom", fontsize=10, color=INK)
    bracket(t[a], t[ip], 1.08, "rise time"); bracket(e0, e1, 1.30, "energy duration 5–95%")
    ax.plot([t[ip]], [1], "o", color=INK, ms=4)
    ax.set_ylim(0, 1.5); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_xlim(t[a] - 25, t[b] + 25); ax.set_xlabel("s")
    ax.set_title(f"Example: one snow avalanche\n{z['sta'][i]}, {z['d_km'][i]:.1f} km (broadband envelope)", loc="left", fontsize=10.5, color=INK)


def panel(ax, f, title, unit, logx, R, S):
    rng = np.random.default_rng(1); groups = list(COL)
    for k, g in enumerate(groups):
        v = R.loc[R.group == g, f].dropna().values
        if logx:
            v = np.clip(v, 1, None)
        y = k + rng.uniform(-0.22, 0.22, len(v))
        ax.scatter(v, y, s=10 if g in ("icequake", "summit LF") else 22, c=COL[g], alpha=0.55 if g in ("icequake", "summit LF") else 0.9,
                   edgecolor="white", lw=0.4, zorder=3)
        ax.plot([np.median(v)] * 2, [k - 0.33, k + 0.33], color=INK, lw=1.6, zorder=4)
    v = S[f].dropna().values
    if logx:
        v = np.clip(v, 1, None)
    q = np.percentile(v, [5, 25, 50, 75, 95]); k = len(groups)
    ax.plot([q[0], q[4]], [k, k], color=MUT, lw=1); ax.add_patch(plt.Rectangle((q[1], k - 0.22), q[3] - q[1], 0.44, color=GRID, zorder=2))
    ax.plot([q[2]] * 2, [k - 0.3, k + 0.3], color=INK, lw=1.6, zorder=4)
    if logx:
        ax.set_xscale("log"); ax.set_xticks([2, 5, 10, 20, 50, 100]); ax.set_xticklabels(["2", "5", "10", "20", "50", "100"])
        ax.set_xlim(1, 150)
    else:
        lo, hi = np.nanpercentile(np.r_[R[f].dropna(), v], [1, 99]); ax.set_xlim(lo - 1, hi + 1); ax.axvline(0, color=GRID, lw=0.8, zorder=1)
    ax.set_ylim(len(groups) + 0.6, -0.6); ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.grid(axis="x", color=GRID, lw=0.5); ax.set_title(f"{title}, {unit}", loc="left", fontsize=10.5, color=INK)


def main():
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet"); R = R[R.group.isin(COL)]
    S = pd.read_parquet(f"{W}/physics_catalog/events.parquet")
    fig = plt.figure(figsize=(13.333, 7.5), facecolor=BG)
    fig.text(0.04, 0.945, "REFERENCE FEATURES", fontsize=11, color=MUT, fontweight="bold")
    fig.text(0.04, 0.885, "Seven numbers per event, all from the seismic envelope", fontsize=22, color=INK)
    gs = fig.add_gridspec(2, 5, left=0.04, right=0.975, top=0.77, bottom=0.07, wspace=0.28, hspace=0.45,
                          width_ratios=[1.35, 1, 1, 1, 1])
    example(fig.add_subplot(gs[0, 0]))
    slots = [gs[0, 1], gs[0, 2], gs[0, 3], gs[1, 1], gs[1, 2], gs[1, 3], gs[1, 4]]
    for sl, (f, title, unit, logx) in zip(slots, FEATS):
        panel(fig.add_subplot(sl), f, title, unit, logx, R, S)
    lg = fig.add_subplot(gs[0, 4]); lg.axis("off")
    for k, g in enumerate(COL):
        n = int((R.group == g).sum())
        lg.scatter([0.05], [k], s=60, c=COL[g], edgecolor="white"); lg.text(0.14, k, f"{NAME[g]} ({n})", va="center", fontsize=11, color=INK)
    lg.add_patch(plt.Rectangle((0.0, len(COL) - 0.2), 0.1, 0.4, color=GRID)); lg.text(0.14, len(COL), f"catalog su ({len(S):,})", va="center", fontsize=11, color=INK)
    lg.plot([0.0, 0.1], [len(COL) + 1] * 2, color=INK, lw=1.6); lg.text(0.14, len(COL) + 1, "median", va="center", fontsize=11, color=INK)
    lg.set_xlim(0, 1); lg.set_ylim(len(COL) + 1.6, -0.6)
    nt = fig.add_subplot(gs[1, 0]); nt.axis("off")
    nt.text(0, 0.95, "How each number is made", fontsize=11, color=INK, fontweight="bold", va="top", transform=nt.transAxes)
    nt.text(0, 0.82, "1. Envelopes in 1–2, 2–4, 4–8, 8–16 Hz\n    at every station (velocity).\n"
            "2. Window: 2× noise before to\n    2× noise after the peak.\n"
            "3. Remove station, distance and SNR\n    effects (fit on point sources).\n"
            "4. Median over stations, SNR ≥ 15 dB.\n\n"
            "Box: catalog su 25–75%, line 5–95%.", fontsize=10, color=MUT, va="top", transform=nt.transAxes, linespacing=1.35)
    fig.savefig(f"{F}/features_slide.png", dpi=150, facecolor=BG); plt.close(fig)
    print(R.groupby("group")[[f for f, *_ in FEATS]].median().round(1).to_string())


if __name__ == "__main__":
    main()
