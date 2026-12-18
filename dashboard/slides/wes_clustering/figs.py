"""Figures for the Wes clustering deck (12 Dec 2026): continuum, duration at equal size, scored references, one high-P vs
one low-P example. Numbers for the native charts go to figs/numbers.json.
  ~/miniconda3/envs/surface/bin/python dashboard/slides/wes_clustering/figs.py
Out: dashboard/slides/wes_clustering/figs/*.png, numbers.json
"""
import os, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt, hilbert

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "figs"); os.makedirs(F, exist_ok=True)
W = "/data/wsd01/ak287/source/epoch"
INK, MUT, GRID = "#13212B", "#75848E", "#D3DDE1"
COL = {"rockfall": "#B2402A", "ice fall": "#D48A00", "snow avalanche": "#0072B2", "icequake": "#75848E", "summit LF": "#1F7A4A"}
FEATS = ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "hf_48_24_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False})


def continuum():
    S = pd.read_parquet(f"{W}/physics_catalog/events.parquet").dropna(subset=FEATS)
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet"); R = R[R.group.isin(COL)].dropna(subset=FEATS)
    X = S[FEATS].copy()
    for c in ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r"]:
        X[c] = np.log10(X[c].clip(lower=0.1))
    mu, sd = X.mean(), X.std(); Z = ((X - mu) / sd).values
    U, s, Vt = np.linalg.svd(Z - Z.mean(0), full_matrices=False); V = Vt[:2].T
    if np.corrcoef(Z @ V[:, 0], X.dur_e_bb_r)[0, 1] < 0:
        V[:, 0] *= -1
    P = Z @ V; ev = s[:2] ** 2 / (s ** 2).sum()
    XR = R[FEATS].copy()
    for c in ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r"]:
        XR[c] = np.log10(XR[c].clip(lower=0.1))
    PR = ((XR - mu) / sd).values @ V
    fig, ax = plt.subplots(figsize=(10, 5.6))
    ax.hexbin(P[:, 0], P[:, 1], gridsize=70, cmap="Greys", bins="log", mincnt=1, extent=(-4.5, 6, -4.5, 4.5), linewidths=0)
    for g, c in COL.items():
        m = (R.group == g).values
        ax.scatter(PR[m, 0], PR[m, 1], s=34 if g not in ("icequake", "summit LF") else 14, c=c, edgecolor="white", lw=0.6,
                   label=f"{g} ({m.sum()})", zorder=3, alpha=0.95 if g not in ("icequake", "summit LF") else 0.7)
    ax.set_xlim(-4.5, 6); ax.set_ylim(-4.5, 4.5)
    ax.set_xlabel(f"PC1 ({ev[0]:.0%}): short, impulsive  →  long, emergent"); ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
    ax.legend(frameon=False, loc="upper right", fontsize=11, markerscale=1.3)
    ax.text(-4.3, -4.2, f"grey: {len(S):,} catalog su (density, log)", color=MUT, fontsize=11)
    fig.tight_layout(); fig.savefig(f"{F}/continuum.png", dpi=200); plt.close(fig)
    return dict(n_su=len(S), ev1=float(ev[0]), ev2=float(ev[1]))


def duration():
    E = pd.DataFrame(json.loads(open(os.path.join(HERE, "..", "..", "ref_gallery", "data.js")).read()[len("window.REF="):-1])["events"])
    r = E[(E.region == "Rainier") & E.group.isin(["rockfall", "snow avalanche"])].dropna(subset=["dur_e_bb_r", "size"])
    fig, ax = plt.subplots(figsize=(10, 5.6))
    for g in ["rockfall", "snow avalanche"]:
        z = r[r.group == g]; ax.scatter(z["size"], z.dur_e_bb_r, s=90, c=COL[g], edgecolor="white", lw=1, label=f"{g} ({len(z)})", zorder=3)
    ax.set_yscale("log"); ax.set_yticks([5, 10, 20, 50, 100]); ax.set_yticklabels(["5", "10", "20", "50", "100"])
    ax.set_xlabel("size (log10 reduced amplitude)  →  bigger"); ax.set_ylabel("network duration (s, path-corrected)")
    ax.legend(frameon=False, loc="upper left", fontsize=12); ax.grid(axis="y", color=GRID, lw=0.6)
    ax.text(0.99, 0.03, "Rainier references (ESEC, flow log, NPS)", transform=ax.transAxes, ha="right", color=MUT, fontsize=11)
    fig.tight_layout(); fig.savefig(f"{F}/duration.png", dpi=200); plt.close(fig)


def refs_scored():
    V = pd.read_parquet("/data/wsd01/ak287/subtype/ref_aval/refs.parquet")
    S = pd.read_parquet("/data/wsd01/ak287/subtype/aval_score/events.parquet")
    fig, ax = plt.subplots(figsize=(10, 5.6)); bins = np.linspace(-0.8, 1.0, 46)
    h, e = np.histogram(S.ex.clip(-0.79, 0.99), bins, density=True)
    ax.fill_between(e[:-1], 0, h / h.max() * 0.9, step="post", color=GRID, zorder=1)
    ax.text(-0.78, 0.95, "all 33k catalog su", color=MUT, fontsize=11)
    rng = np.random.default_rng(0)
    for k, g in enumerate(["rockfall", "ice fall", "snow avalanche"]):
        z = V[V.group == g]; y = 1.35 + 0.45 * k + rng.uniform(-0.1, 0.1, len(z))
        ax.scatter(z.ex, y, s=80, c=COL[g], edgecolor="white", lw=1, zorder=3)
        ax.text(-0.78, 1.35 + 0.45 * k, f"{g} ({len(z)})", va="center", color=COL[g], fontsize=12, fontweight="bold")
        if g == "snow avalanche":
            nps = z[z.ref.str.startswith("mora")].sort_values("ex")
            for j, (_, q) in enumerate(nps.iterrows()):
                yy = y[list(z.index).index(_)]
                ax.annotate(f"NPS {pd.Timestamp(q.t).strftime('%Y-%m-%d')}", (q.ex, yy), xytext=(0.12 + 0.24 * j, 2.72), textcoords="data",
                            ha="center", fontsize=9, color=INK, arrowprops=dict(arrowstyle="-", color=MUT, lw=0.6))
    ax.axvline(0.2, color=INK, ls=":", lw=1); ax.text(0.21, 0.4, "long tail\n(> 1.6× expected)", fontsize=10, color=INK)
    ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-0.8, 1.0); ax.set_ylim(0, 2.85)
    ax.set_xlabel("excess duration (log10): how much longer than its size, distance and SNR predict")
    fig.tight_layout(); fig.savefig(f"{F}/refs_scored.png", dpi=200); plt.close(fig)


def bp(x, fs, lo, hi):
    return sosfiltfilt(butter(4, [lo, min(hi, 0.45 * fs)], btype="band", fs=fs, output="sos"), x - np.mean(x))


def example():
    K = pd.read_csv("/data/wsd01/ak287/subtype/infra_scan/aval_blind/key.csv").set_index("code")
    E = pd.read_csv("/data/wsd01/ak287/subtype/infra_scan/aval_blind/events.csv").set_index("code")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.2), sharex=True)
    out = {}
    for ax, code, ttl in [(axs[0], "B25", "high score"), (axs[1], "B12", "low score")]:
        eid, t0 = K.loc[code, "id"], pd.Timestamp(E.loc[code, "t0"])
        z = np.load(f"{W}/full_net/wave_multi/{eid}.npz", allow_pickle=True); off = (t0 - pd.Timestamp(str(z["start"]))).total_seconds()
        idx = [i for i in np.argsort(z["dist"]) if str(z["channel"][i]).endswith("Z")][:8]
        row = 0
        for i in idx:
            x = np.asarray(z["data"][i], float); fs = float(z["fs"][i])
            if np.allclose(x, 0):
                continue
            y = bp(x, fs, 1, 20); t = np.arange(len(y)) / fs - off; m = (t > -30) & (t < 150)
            ax.plot(t[m], y[m] / np.abs(y[m]).max() * 0.45 - row, color=INK, lw=0.5)
            ax.text(-31, -row, f"{z['stations'][i]} {z['dist'][i]:.0f} km", ha="right", va="center", fontsize=9, color=MUT); row += 1
        q = np.load(f"/data/wsd01/ak287/subtype/infra_scan/aval_blind/infra/{eid}.npz", allow_pickle=True)
        oi = (t0 - pd.Timestamp(str(q["start"]))).total_seconds()
        for i in np.argsort(q["dist"])[:3]:
            x = np.asarray(q["data"][i], float); fs = float(q["fs"][i])
            if len(x) < 10 * fs or np.allclose(x, 0):
                continue
            y = bp(x, fs, 1, 10); t = np.arange(len(y)) / fs - oi; nz = np.std(y[(t >= -115) & (t < -45)]) or 1
            m = (t > -30) & (t < 150); ax.plot(t[m], np.clip(y[m] / (5 * nz), -1, 1) * 0.45 - row, color="#B8327E", lw=0.5)
            ax.text(-31, -row, f"{q['stations'][i]} infra", ha="right", va="center", fontsize=9, color="#B8327E"); row += 1
        k = K.loc[code]
        ax.set_title(f"{code} · {ttl}: P {k.p_aval:.2f}, M {k.M:.2f}, {10 ** k.ex:.1f}× expected duration", fontsize=12, color=INK, loc="left")
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-30, 150); ax.set_xlabel("s after catalog time")
        out[code] = dict(p=float(k.p_aval), M=float(k.M), ex=float(k.ex), grp=k.grp)
    fig.tight_layout(); fig.subplots_adjust(left=0.1, wspace=0.28); fig.savefig(f"{F}/example.png", dpi=200); plt.close(fig)
    return out


def blind():
    L = pd.read_csv("/data/wsd01/ak287/subtype/infra_scan/aval_blind/labels_joined.csv")
    L["lab"] = L.label.map({"avalanche": "avalanche", "rockfall": "rock / ice fall", "icefall": "rock / ice fall",
                            "quake": "earthquake / icequake", "noise": "other", "unsure": "can't tell"})
    T = pd.crosstab(L.grp, L.lab).reindex(["high", "mid", "low", "heard"]).fillna(0).astype(int)
    return {c: T[c].tolist() if c in T else [0, 0, 0, 0] for c in ["avalanche", "rock / ice fall", "earthquake / icequake", "other", "can't tell"]}


if __name__ == "__main__":
    N = dict(continuum=continuum(), example=example(), blind=blind())
    duration(); refs_scored()
    json.dump(N, open(f"{F}/numbers.json", "w"), indent=1); print(json.dumps(N, indent=1)); print("FIGS_DONE")
