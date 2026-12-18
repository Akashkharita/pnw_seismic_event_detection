import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score
from event_net import event_feats
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch6_event_level"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, V3, AMB, TINT = "#2a78d6", "#9a9993", "#eda100", "#f4f3ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
f = event_feats("/data/wsd01/ak287/event_net", "v13"); sm = event_feats("/data/wsd01/ak287/event_net_summit", "v13")
Q = [c for c in f if c.startswith("q_")]; PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]; AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]
AMPn = [c for c in AMP if c != "top_d_summit"]
CL = ["eq", "px", "su"]; tr = f[f.split == "train"]; A = f[(f.split == "test") & (f.source == "pnsn")]
y = tr.cls.map(CL.index).to_numpy(); w = 1 / pd.Series(y).map(pd.Series(y).value_counts()).to_numpy(); ya = A.cls.map(CL.index).to_numpy(); rnd = sm.in_random.astype(bool).to_numpy()
runs = [("chosen", Q + AMP + PICK), ("no summit\ndistance", Q + AMPn + PICK), ("no\namplitude", Q + PICK), ("no summit,\nno Quake-\nXNet", [c for c in AMPn if c != "n_det"] + PICK)]
res = []
for name, cols in runs:
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=w)
    pa, pb = clf.predict(A[cols]), clf.predict(sm[cols])
    res.append((name, f1_score(ya, pa, average="macro"), (pb[rnd] == 1).mean()))
print(res)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.04, 0.955, "BACKUP", fontsize=12, color=AMB, fontweight="bold", va="top")
fig.text(0.04, 0.918, "What if there is no summit, or a quarry next door?", fontsize=22, fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.858, "'Distance of the loudest stations from the summit' is a crude location feature. The classifier retrained without it:", fontsize=13.5, color=INK2, va="top")
cols_ = [SU, "#7fb0ea", "#c9c8c1", "#c9c8c1"]
for k, (key, ttl, fmt, lim) in enumerate(((1, "Test A: macro F1 (higher better)", lambda v: f"{v:.3f}", (0.85, 0.96)), (2, "Test B: summit → px (lower better)", lambda v: f"{100 * v:.1f}%", (0, 0.03)))):
    a = fig.add_axes([0.07 + k * 0.31, 0.33, 0.25, 0.4]); x = np.arange(len(res)); vals = [r[key] for r in res]
    a.bar(x, vals, 0.62, color=cols_)
    for i, v in enumerate(vals): a.text(i, v + (lim[1] - lim[0]) * 0.015, fmt(v), ha="center", fontsize=11.5, fontweight="bold" if i < 2 else None)
    a.set_ylim(*lim); a.set_xticks(x, [r[0] for r in res], fontsize=10); a.set_title(ttl, loc="left", fontsize=12.5, fontweight="bold", color=INK)
    a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.tick_params(axis="y", labelsize=10.5)
    if k == 1: a.yaxis.set_major_formatter(lambda q_, _: f"{100 * q_:.1f}%")
fig.text(0.04, 0.205, f"Dropping it costs {res[0][1] - res[1][1]:.3f} in F1 and {100 * (res[1][2] - res[0][2]):.1f} points of summit\nexplosions: amplitude decay, the pickers and QuakeXNet carry\nthe result. (A rerun of the same fit moved F1 by 0.002 and\nsummit explosions by 0.5 points.)", fontsize=12.5, color=INK, va="top", linespacing=1.45)
qa = [("What does it measure?", "Where the event is, roughly: the three\nloudest stations' positions, weighted\nby amplitude. At Rainier surface events\nsit on the edifice, blasts at quarries\ntens of km away (benchmark: median\n37 km, none within 10 km)."),
      ("No summit?", "Use the volcano's centre or the area\nwhere surface events happen, a real\nlocation if the network has one, or\ndrop the feature (−0.01 F1)."),
      ("A quarry next door?", "Then this feature misleads. Use distance\nto each known quarry, add time of day\n(left out here only so the clock stays an\nindependent check on blasts), and retrain\nstage 2 on local labelled events.")]
y0 = 0.81
for t1, body in qa:
    h = 0.065 + 0.033 * (body.count("\n") + 1)
    fig.patches.append(FancyBboxPatch((0.66, y0 - h), 0.32, h - 0.012, boxstyle="round,pad=0.004,rounding_size=0.01", transform=fig.transFigure, color=TINT, lw=0))
    fig.text(0.675, y0 - 0.02, t1, fontsize=13.5, fontweight="bold", color=INK, va="top"); fig.text(0.675, y0 - 0.058, body, fontsize=11.5, color=INK2, va="top", linespacing=1.35)
    y0 -= h + 0.005
fig.text(0.04, 0.008, "Inputs: chosen 21 = 9 QuakeXNet + 5 amplitude + 7 picker; no summit distance 20; no amplitude 16 (QuakeXNet + pickers); last bar 10 (amplitude decay, its fit,\n"
         "stations > 10 dB + 7 picker; 'stations that detect it' also dropped, since it uses QuakeXNet). Tests as in the chapter; QuakeXNet v13; station QC applied.", fontsize=10, color=MUTED, va="bottom")
fig.savefig(f"{OUT}/12_backup_summit.png"); plt.close(fig)
