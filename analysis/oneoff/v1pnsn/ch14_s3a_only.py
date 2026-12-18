import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch14_lf"; RV = "/data/wsd01/ak287/summit_eq_review"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, EQ, LF, AMB, BAD, TINT = "#2a78d6", "#eb6834", "#8a5cc7", "#eda100", "#d03b3b", "#f4f3ee"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="LOW-FREQUENCY EARTHQUAKES"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
E = pd.read_csv(f"{RV}/events.csv"); GN = {"eq_eq": ("earthquakes called eq", EQ), "eq_su_deep": ("PNSN eq called su, below sea level", "#b39ddb"), "eq_su_shallow": ("PNSN eq called su, above sea level", LF), "su_su": ("surface events", SU)}

exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch14_s3a.py").read())
