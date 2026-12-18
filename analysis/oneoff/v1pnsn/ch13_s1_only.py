import sys, json, re, numpy as np, pandas as pd, matplotlib
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/trends")
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon
from matplotlib.colors import LogNorm
import south_flank as SF
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch13_glaciers"; T = f"{R0}/data/trends"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, AMB, BAD, TINT, GOOD, ICE = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a", "#cfe6f3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="GLACIERS"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
G = SF.glaciers()
c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "t_onset", "lat", "lon", "d_summit_km", "u90_km"])
s = c[(c.label == "su") & c.lat.notna() & c.t_onset.dt.year.between(2021, 2025)].copy()
s["x"] = (s.lon - SF.SUMMIT[1]) * SF.KX; s["y"] = (s.lat - SF.SUMMIT[0]) * SF.KY
near = s[(s.x.abs() < 12) & (s.y.abs() < 12)]
rng = np.random.default_rng(0); sub = near.sample(min(len(near), 60000), random_state=0)
sub["glacier"] = SF.which(sub.x.to_numpy(), sub.y.to_numpy(), G)
from scipy.spatial import ConvexHull
from scipy.spatial.distance import pdist
area = {}; length = {}
for nm, ring in G:
    xx, yy = ring[:, 0], ring[:, 1]; A = 0.5 * abs(np.dot(xx, np.roll(yy, 1)) - np.dot(yy, np.roll(xx, 1)))
    area[nm] = area.get(nm, 0) + A; length[nm] = max(length.get(nm, 0), pdist(ring[ConvexHull(ring).vertices]).max())
big = sorted(area, key=area.get, reverse=True)[:14]; width = {k: area[k] / length[k] for k in big}

# ---------- 1: where ----------
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch13_s1.py").read())

# ---------- 2: resolution ----------
