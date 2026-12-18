import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from event_net import event_feats
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch7_final_labels"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"eq": "#eb6834", "px": "#1baf7a", "su": "#2a78d6", "nz": "#0b0b0b"}; AMB, BAD, TINT = "#eda100", "#d03b3b", "#f4f3ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
X = pd.read_pickle("/data/wsd01/ak287/px_fix/px_table.pkl"); night = (X.local_hour >= 20) | (X.local_hour <= 5)
f = event_feats("/data/wsd01/ak287/event_net", "v13"); t = f[(f.split == "train") & (f.source == "pnsn")]
G = {"eq": t[t.cls == "eq"], "px": t[t.cls == "px"], "su": t[t.cls == "su"], "nz": X[night & ~X.pnsn]}
NM = {"eq": "earthquakes (training)", "px": "explosions (training)", "su": "surface events (training)", "nz": "night 'explosions' (mostly noise)"}
F = [("nE", "Earthquake-onset\nflags (stations)", "rules out earthquake", "{:.0f}"),
     ("top_d_summit", "Loudest stations'\nsummit distance (km)", "rules out surface event", "{:.1f}"),
     ("amp_decay", "Amplitude fall-off\nwith distance (/km)", "rules out surface event", "{:.3f}"),
     ("q_px_mean", "QuakeXNet mean\np(explosion)", "leans explosion", "{:.2f}")]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.04, 0.955, "FINAL LABELS", fontsize=12, color=AMB, fontweight="bold", va="top")
fig.text(0.04, 0.918, "Why noise ends up as 'explosion'", fontsize=22, fontweight="bold", color=INK, va="top")
fig.text(0.04, 0.858, "The classifier must pick earthquake, explosion or surface event: it has no 'not an event' option. Medians of four inputs:", fontsize=13.5, color=INK2, va="top")
for k, (c, ttl, why, fmt) in enumerate(F):
    a = fig.add_axes([0.05 + k * 0.165, 0.3, 0.13, 0.42])
    order = ["eq", "px", "su", "nz"]
    for i, g in enumerate(order):
        v = G[g][c].median()
        a.plot([0, v], [i, i], color=GRID, lw=1.5, zorder=1); a.scatter([v], [i], s=170 if g == "nz" else 120, color=COL[g], zorder=3, marker="D" if g == "nz" else "o")
        a.text(v, i + 0.3, fmt.format(v), ha="center", fontsize=11, color=INK, fontweight="bold" if g == "nz" else None)
    a.set_yticks([]); a.set_ylim(-0.6, 3.8); a.spines["left"].set_visible(False); a.tick_params(axis="x", labelsize=10)
    lo, hi = a.get_xlim(); a.set_xlim(min(lo, 0) - 0.05 * (hi - lo), hi + 0.12 * (hi - lo))
    a.set_title(ttl, loc="left", fontsize=11.5, fontweight="bold", color=INK, pad=10)
    a.text(0, -0.12, why, transform=a.transAxes, fontsize=11, color=BAD if k < 3 else COL["px"], fontweight="bold", va="top")
for i, g in enumerate(["eq", "px", "su", "nz"]):
    fig.text([0.04, 0.22, 0.4, 0.6][i], 0.172, ("◆ " if g == "nz" else "● ") + NM[g], fontsize=11, color=COL[g], fontweight="bold")
fig.patches.append(FancyBboxPatch((0.72, 0.2), 0.26, 0.55, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=TINT, lw=0))
fig.text(0.735, 0.73, "Three doors, two shut", fontsize=14.5, fontweight="bold", color=INK, va="top")
fig.text(0.735, 0.675, "Not an earthquake: no picker\nsees an earthquake onset.\n\nNot a surface event: noise has no\nsource, so the 'loudest' station is\nrandom (mostly away from the\nsummit) and amplitude stays flat.\n\nWhat is left looks like a distant\nquarry blast: weak, far, flat,\nno earthquake picks. Explosion\nbecame the catch-all class.",
         fontsize=11.5, color=INK2, va="top", linespacing=1.4)
fig.text(0.04, 0.125, "Hence the clean-up after the classifier: a distant-earthquake flag and a blast score. A cleaner fix for the future: a fourth class,\n"
         "'not an event', trained on such night detections.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
fig.text(0.04, 0.012, "Night 'explosions': classifier explosions at 20–06 h local, not matched to PNSN (n = %s); training: PNSN events 2010–20 (800 eq, 219 px, 800 su)." % f"{len(G['nz']):,}",
         fontsize=10, color=MUTED, va="bottom")
fig.savefig(f"{OUT}/2b_why_noise.png"); plt.close(fig)
print("ok")
