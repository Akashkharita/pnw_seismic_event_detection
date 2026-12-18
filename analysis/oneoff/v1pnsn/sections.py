# Contents slide + one section-break slide per section (current section highlighted, no numbers).
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import textwrap
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/sections"
INK, INK2, MUTED, GRID, BG, AMB = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#ffffff", "#eda100"
plt.rcParams.update({"font.family": "DejaVu Sans", "figure.facecolor": BG, "savefig.facecolor": BG})
S = [("QuakeXNet on Rainier: the first catalog", "Detecting 15 years of events, checking them against PNSN, locating them"),
     ("What went wrong in the first catalog", "Explosions that are not blasts; events split and merged by the association"),
     ("Building catalog v2", "Fixing the association, retraining QuakeXNet, one label per event"),
     ("Where and how big", "Locations, magnitudes and the final catalog"),
     ("What the catalog tells us", "Precursors, seasons and 15-year trends, glaciers"),
     ("Beyond three classes", "Low-frequency summit earthquakes and types of surface events")]
SLUG = ["v1", "v1_problems", "v2", "location_magnitude", "science", "event_types"]

def outline(fig, x0, y0, y1, cur=None, big=False):
    dy = (y0 - y1) / (len(S) - 1)
    for i, (t, s) in enumerate(S):
        y = y0 - i * dy; on = cur is None or i == cur
        if big:
            fig.text(x0, y, t, fontsize=26, fontweight="bold", color=INK, va="center")
            fig.text(x0, y - 0.048, s, fontsize=15, color=INK2, va="center"); continue
        if i == cur: fig.patches.append(Rectangle((x0 - 0.02, y - 0.03), 0.006, 0.06, transform=fig.transFigure, color=AMB))
        fig.text(x0, y, textwrap.fill(t, 26), fontsize=16, fontweight="bold" if on else "normal", color=INK if on else "#b9b7af", va="center", linespacing=1.2)

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.06, 0.9, "OUTLINE", fontsize=14, color=AMB, fontweight="bold", va="top")
fig.text(0.06, 0.855, "A 15-year catalog of surface events at Mount Rainier", fontsize=26, fontweight="bold", color=INK, va="top")
outline(fig, 0.08, 0.7, 0.13, big=True)
fig.savefig(f"{OUT}/0_contents.png"); plt.close(fig)

for k, (t, s) in enumerate(S):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
    fig.patches.append(Rectangle((0, 0), 0.64, 1, transform=fig.transFigure, color="#f6f5f1"))
    tw = textwrap.fill(t, 19); nl = tw.count("\n") + 1
    fig.text(0.07, 0.64, "SECTION", fontsize=14, color=AMB, fontweight="bold", va="bottom")
    fig.text(0.07, 0.62, tw, fontsize=40, fontweight="bold", color=INK, va="top", linespacing=1.15)
    fig.text(0.07, 0.62 - nl * 0.1 - 0.04, textwrap.fill(s, 48), fontsize=17, color=INK2, va="top", linespacing=1.4)
    outline(fig, 0.7, 0.8, 0.2, cur=k)
    fig.savefig(f"{OUT}/section_{k + 1}_{SLUG[k]}.png"); plt.close(fig)
