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
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch13_s2.py").read())

# ---------- 3: apparent trends ----------
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch13_s3.py").read())

# ---------- 4: snouts ----------
S = json.load(open(f"{T}/snout_events.json")); yrs = ["2021", "2022", "2023", "2024", "2025"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Glacier snouts: seasonal, but steady over five years", "17 stations up on every counted day, 2021–25; surface events relocated with them, by distance from the summit")
a = fig.add_axes([0.07, 0.2, 0.45, 0.55]); bands = [("summit", "summit (< 2 km)", INK), ("upper", "upper (2–5 km)", SU), ("lower", "snouts (5–10 km)", GOOD), ("outer", "outer (> 10 km)", MUTED)]
for k_, nm, col in bands:
    v = [S[k_]["rate"][y] for y in yrs]; a.plot([int(y) for y in yrs], v, color=col, lw=2.6, marker="o", label=f"{nm}: ×{S[k_]['recent']:.2f}")
a.set_xticks([int(y) for y in yrs]); a.set_ylabel("surface events per day"); a.set_ylim(0, 17); a.legend(frameon=False, fontsize=11, loc="upper left", ncol=2)
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("Rate per year (2024–25 vs 2021–22 in legend)", loc="left", fontsize=13, fontweight="bold", color=INK)
b = fig.add_axes([0.6, 0.2, 0.36, 0.55]); y = np.arange(4)[::-1]
for yy, (k_, nm, col) in zip(y, bands):
    v, lo, hi = S[k_]["T_summer"]; b.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="o", ms=10, color=col, capsize=5, lw=2); b.text(hi + 0.002, yy, f"×{v:.3f}", fontsize=11, va="center")
b.axvline(1, color=INK2, lw=1.2); b.set_yticks(y, [b_[1] for b_ in bands], fontsize=11); b.set_xlim(0.96, 1.03); b.spines["left"].set_visible(False)
b.set_xlabel("change per +1 °C (3-day, summer)"); b.grid(axis="x", color=GRID); b.set_axisbelow(True); b.set_title("Response to a summer warm spell", loc="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.04, 0.1, "The snout band, where melt-season rockfall would show first, is flat over 2021–25 (×0.98) and does not rise in warm spells; it peaks\n"
         "every September–October. Five years is short for a trend, and only about half of these events can be located.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "data/trends/snout_events.json (src/trends/snout_events.py), claim C60. Weather: Paradise SNOTEL (1,563 m).")
fig.savefig(f"{OUT}/4_snouts.png"); plt.close(fig)

# ---------- 5: summary ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What we can say about individual glaciers", "Where events are: yes. Glacier-by-glacier trends: not yet")
cols3 = [("Can say", GOOD, "• Where surface events sit, by\n  drainage and side of the mountain\n• Their seasonal cycle by distance:\n  summit in spring, snouts in\n  September–October\n• No side changes significantly once\n  the station set is fixed"),
         ("Cannot say yet", AMB, "• A trend for one glacier: locations\n  (~2 km off) are wider than the\n  glaciers (~1 km)\n• A change under ×2 on one side\n• Distance-band rates before 2021\n  (the 17-station set starts then)"),
         ("Needed", SU, "• Relocate all 16 years with one\n  fixed station set\n• Sharper locations near the snouts\n  (sub-km)\n• Event types (rock fall, ice fall,\n  avalanche) per glacier")]
for k, (t1, col, body) in enumerate(cols3):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.14, 0.29, 0.64, TINT)
    fig.patches.append(FancyBboxPatch((x0, 0.765), 0.29, 0.012, boxstyle="square,pad=0", transform=fig.transFigure, color=col, lw=0))
    fig.text(x0 + 0.018, 0.74, t1, fontsize=15, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Claims C24, C56–C57, C60; data/trends.")
fig.savefig(f"{OUT}/5_summary.png"); plt.close(fig)
print("ok", len(near), wd.round(2).to_dict(), old)
