import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LogNorm
from pick_summit import STATIONS, SUMMIT
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch8_location"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, AMB, BAD, TINT, GOOD = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a"
MC = {"onset_median": INK, "enveloc": "#7a5cc7", "a4": SU, "env_onset": "#2f8f8f", "amp_max_snr2": "#c47a12", "summit": MUTED}
MN = {"onset_median": "catalog location (median)", "enveloc": "ENVELOC", "a4": "a4 picker onsets", "env_onset": "envelope onsets", "amp_max_snr2": "AmpLoc, gated", "summit": "'it was at the summit'"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="LOCATION"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def arrow(fig, a, b):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2, color=INK2))
pc = lambda v, d=0: f"{100 * v:.{d}f}%"
coslat = np.cos(np.radians(SUMMIT[0]))
c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "lat", "lon", "u90_km", "loc_n_methods", "n_det", "d_summit_km"])
c["located"] = c.lat.notna(); s = c[c.label == "su"]; L = c[c.located]
R = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_errors.csv")

nm = L.loc_n_methods.value_counts().sort_index()
exec(open('/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch8_s1.py').read())
