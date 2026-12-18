"""Figures for the Wes QC slides (18 Dec 2026): one surging high-P event vs one low-P window that holds separate events
(user blind labels, claim C148), plus the numbers for the native charts (C147, C148) in figs/numbers.json.
  ~/miniconda3/envs/surface/bin/python dashboard/slides/wes_qc/figs.py
Out: dashboard/slides/wes_qc/figs/{surges.png, numbers.json}
"""
import os, glob, json
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt

HERE = os.path.dirname(os.path.abspath(__file__)); F = os.path.join(HERE, "figs"); os.makedirs(F, exist_ok=True)
W, C = "/data/wsd01/ak287/source/epoch", "/data/wsd01/ak287/coherence"
INK, MUT, GRID = "#13212B", "#75848E", "#D3DDE1"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 12, "axes.edgecolor": GRID, "axes.labelcolor": INK,
                     "xtick.color": MUT, "ytick.color": MUT, "axes.spines.top": False, "axes.spines.right": False})


def bp(x, fs, lo, hi):
    return sosfiltfilt(butter(4, [lo, min(hi, 0.45 * fs)], btype="band", fs=fs, output="sos"), x - np.mean(x))


def surges():
    K = pd.read_csv(f"{C}/multi_review/labels_joined.csv").set_index("code")
    E = pd.read_csv(f"{C}/multi_review/events.csv").set_index("code")
    fig, axs = plt.subplots(1, 2, figsize=(12, 6.2), sharex=True)
    for ax, code, ttl in [(axs[0], "M20", "high avalanche score"), (axs[1], "M31", "low avalanche score")]:
        eid, t0 = K.loc[code, "id"], pd.Timestamp(E.loc[code, "t0"])
        z = np.load(f"{W}/full_net/wave_multi/{eid}.npz", allow_pickle=True); off = (t0 - pd.Timestamp(str(z["start"]))).total_seconds()
        row = 0
        for i in [i for i in np.argsort(z["dist"]) if str(z["channel"][i]).endswith("Z")]:
            x = np.asarray(z["data"][i], float); fs = float(z["fs"][i])
            if np.allclose(x, 0) or row == 8:
                continue
            y = bp(x, fs, 1, 20); t = np.arange(len(y)) / fs - off; m = (t > -30) & (t < 150)
            ax.plot(t[m], y[m] / np.abs(y[m]).max() * 0.45 - row, color=INK, lw=0.5)
            ax.text(-31, -row, f"{z['stations'][i]} {z['dist'][i]:.0f} km", ha="right", va="center", fontsize=9, color=MUT); row += 1
        k = K.loc[code]
        ax.set_title(f"{code} · {ttl} (P {k.p_aval:.2f}, M {k.M:.2f})\nlabelled: {k.ulabel}", fontsize=12, color=INK, loc="left")
        ax.set_yticks([]); ax.spines["left"].set_visible(False); ax.set_xlim(-30, 150); ax.set_xlabel("s after catalog time")
    fig.tight_layout(); fig.subplots_adjust(left=0.1, wspace=0.28); fig.savefig(f"{F}/surges.png", dpi=200); plt.close(fig)


def numbers():
    S = pd.concat([d for d in (pd.read_parquet(f) for f in sorted(glob.glob(f"{C}/env/[12]*.parquet"))) if len(d)])
    bad = (S.off | S.odd).groupby(S.sta).mean().sort_values(ascending=False)
    D = pd.read_parquet(f"{C}/coherence.parquet")
    tiers = D[D.qc_tested.astype(bool)].groupby("tier")[["qc_bad_sta", "qc_multi"]].mean()      # rates among tested events
    tiers["qc_tested"] = D.groupby("tier").qc_tested.mean()
    P = pd.read_csv(f"{C}/ps_review/labels_joined.csv"); M = pd.read_csv(f"{C}/multi_review/labels_joined.csv")
    M["g"] = M.grp.replace({"gallery": "high_multi"})
    out = dict(bad_sta={k.split(".")[1]: round(float(v), 3) for k, v in bad.items()},
               tiers={t: {k: round(float(v), 3) for k, v in r.items()} for t, r in tiers.iterrows()},
               ps=pd.crosstab(P.grp, P.label_y).to_dict("index"), multi=pd.crosstab(M.g, M.ulabel).to_dict("index"),
               n_events=int(len(D)), tested=round(float(D.qc_tested.mean()), 3))
    json.dump(out, open(f"{F}/numbers.json", "w"), indent=1, default=int)
    print(json.dumps(out, default=int)[:1500])


if __name__ == "__main__":
    surges(); numbers()
