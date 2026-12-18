import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch12_seasonal"; T = f"{R0}/data/trends"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, EQ, AMB, BAD, TINT, GOOD = "#2a78d6", "#eb6834", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="SEASONS AND TRENDS"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
MON = ["J", "F", "M", "A", "M", "J", "J", "A", "S", "O", "N", "D"]
c = pd.read_parquet(f"{R0}/data/../../../data/wsd01/ak287/final/catalog.parquet" if False else "/data/wsd01/ak287/final/catalog.parquet", columns=["label", "t_onset", "d_summit_km", "lat", "lon"])
c["y"] = c.t_onset.dt.year; c["m"] = c.t_onset.dt.month
def rel_cycle(df):
    g = df.groupby(["y", "m"]).size().unstack(fill_value=0)
    days = pd.DataFrame({m: [pd.Period(f"{y}-{m:02d}").days_in_month for y in g.index] for m in range(1, 13)}, index=g.index)
    r = g / days; r = r.div(r.mean(1), axis=0); return r
# ---------- 1: cycle ----------
