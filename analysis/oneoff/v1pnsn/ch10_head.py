import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch10_final_output"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834", "far_eq": "#8a5cc7", "noise": "#9a9993"}; AMB, BAD, TINT = "#eda100", "#d03b3b", "#f4f3ee"
NAME = {"su": "surface event", "eq": "earthquake", "px": "explosion", "far_eq": "distant earthquake", "noise": "noise"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="FINAL CATALOG"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def arrow(fig, a, b):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20, lw=2, color=INK2))
pc = lambda v, d=0: f"{100 * v:.{d}f}%"
c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "t_onset", "lat", "M", "u90_km", "trend_usable", "lo2_hum_day", "rcs_degraded", "label_uncertain", "in_training", "pnsn_evid", "comcat_id", "far_quake", "p_blast", "lf_pct", "network_era"])
cnt = c.label.value_counts(); N = len(c)

