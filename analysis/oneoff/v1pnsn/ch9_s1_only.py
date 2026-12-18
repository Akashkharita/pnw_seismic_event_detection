import json, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch9_magnitude"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; AMB, BAD, TINT, PUR = "#eda100", "#d03b3b", "#f4f3ee", "#7a5cc7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="MAGNITUDE"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def arrow(fig, a, b):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2, color=INK2))
rep = open(f"{R0}/data/magnitude/report.txt").read()
def yearly(tag):
    blk = rep.split(tag, 1)[1].split("\n")[0 if tag.endswith(":") else 1] if False else rep.split(tag, 1)[1]
    return {2000 + int(y): float(v) for y, v in re.findall(r"(\d\d): ([+-]\d\.\d\d)", blk.split("(15-year")[0].split("change over")[0])}
held = {2000 + int(y): (float(m), float(s_), int(n)) for y, m, s_, n in re.findall(r"(\d\d): ([+-]\d\.\d\d) \((\d\.\d\d), (\d+)\)", rep)}
allst = yearly("median over ALL stations with SNR >= 6 dB:"); lo2 = yearly("LO2 alone, same events:")
mc = {2000 + int(y): float(v) for y, v in re.findall(r"(\d\d): ([+-]\d\.\d\d)", rep.split("su magnitude of completeness by year")[1])}
coef = json.load(open("/data/wsd01/ak287/magnitude/coefs.json"))

exec(open('/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_s1.py').read())
