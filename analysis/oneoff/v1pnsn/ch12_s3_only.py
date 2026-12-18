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

B = json.load(open(f"{T}/su_budget.json"))
# ---------- 3: step explained ----------
A = B["A"]; steps = [("as is", "0 as is"), ("− events v13\ntrained on", "1 - v13 training events"), ("− LO2 noisy\n(hum) days", "2 - noisy LO2 days"), ("− 3 bad RCS\nmonths", "3 - bad RCS months")]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The 2022 drop was measurement, not the mountain", "RCS + LO2 count with three measurement effects removed one by one, then a 4-station cross-check; 90% ranges")
a = fig.add_axes([0.07, 0.22, 0.42, 0.52]); x = np.arange(4)
for k, (nm, key) in enumerate(steps):
    f = A[key]["f"]; col = BAD if f["hi"] < 1 else GOOD
    a.errorbar(k, f["f"], yerr=[[f["f"] - f["lo"]], [f["hi"] - f["f"]]], fmt="o", ms=11, color=col, capsize=6, lw=2)
    a.text(k + 0.12, f["f"], f"×{f['f']:.2f}", fontsize=12.5, va="center", fontweight="bold", color=col)
O = json.load(open(f"{T}/old_trend.json"))["factors"]["None"]["su"]; a.axvline(3.6, color=AX, lw=1.2, ls=(0, (2, 3)))
a.errorbar(4.25, O["f"], yerr=[[O["f"] - O["lo"]], [O["hi"] - O["f"]]], fmt="D", ms=10, color=INK2, capsize=6, lw=2)
a.text(4.37, O["f"], f"×{O['f']:.2f}", fontsize=12.5, va="center", fontweight="bold", color=INK2)
a.axhline(1, color=INK2, lw=1.2); a.set_xticks(list(x) + [4.25], [s_[0] for s_ in steps] + ["cross-check:\n4 old sites"], fontsize=10); a.set_ylim(0.4, 1.3); a.set_xlim(-0.4, 4.95)
a.set_ylabel("15-year change factor"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_title("Surface events, 2010 → 2025", loc="left", fontsize=13, fontweight="bold", color=INK)
b = fig.add_axes([0.57, 0.22, 0.4, 0.52]); ys = sorted(int(k) for k in A["0 as is"]["rate"])
b.plot(ys, [A["0 as is"]["rate"][str(y)] for y in ys], color=MUTED, lw=1.8, marker="o", ms=4, label="as is")
b.plot(ys, [A["3 - bad RCS months"]["rate"][str(y)] for y in ys], color=SU, lw=2.6, marker="o", label="cleaned")
b.set_ylim(0, 3.5); b.set_xticks(range(2010, 2026, 3)); b.set_ylabel("surface events per day"); b.legend(frameon=False, fontsize=12, loc="lower left"); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.set_title("Yearly rate, RCS + LO2", loc="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.04, 0.12, "After the three corrections the 15-year factor is ×0.88, with a range that includes ×1: no significant change in surface events.\n"
         "Cross-check, 4 old sites (RCS, LO2/LON, RER, FMW; Z-only labels): ×1.03 [0.82–1.25], also no change. Support only: FMW, RER changed sensors.", fontsize=12, color=INK, va="top", linespacing=1.45)
foot(fig, "data/trends/su_budget.json; cross-check data/trends/old_trend.json (old-rule events, no size cut). Order of removal changes each step's share.")
fig.savefig(f"{OUT}/3_step.png"); plt.close(fig)
