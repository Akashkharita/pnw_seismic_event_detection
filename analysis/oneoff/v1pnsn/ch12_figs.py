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
c = pd.read_parquet(f"{R0}/data/../../../data/wsd01/ak287/final/catalog.parquet" if False else "/data/wsd01/ak287/final/catalog.parquet", columns=["label", "t_onset", "d_summit_km"])
c["y"] = c.t_onset.dt.year; c["m"] = c.t_onset.dt.month
def rel_cycle(df):
    g = df.groupby(["y", "m"]).size().unstack(fill_value=0)
    days = pd.DataFrame({m: [pd.Period(f"{y}-{m:02d}").days_in_month for y in g.index] for m in range(1, 13)}, index=g.index)
    r = g / days; r = r.div(r.mean(1), axis=0); return r
# ---------- 1: cycle (own script, with ring map) ----------
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_s1.py").read())

# ---------- 2: raw counts lie ----------
B = json.load(open(f"{T}/su_budget.json"))
raw = c[c.label == "su"].groupby("y").size() / np.where(np.isin(c[c.label == "su"].groupby("y").size().index, [2012, 2016, 2020, 2024]), 366, 365)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Raw counts are not a trend", "Surface events per day: the whole catalog vs a count from two sensors that never changed (UW.RCS and UW.LO2)")
a = fig.add_axes([0.07, 0.2, 0.4, 0.55]); a.bar(raw.index, raw.values, 0.75, color=SU)
for x_, lab in ((2017.95, "Dec 2017"), (2020.6, "Aug 2020"), (2022.7, "Sep 2022")): a.axvline(x_, color=INK, lw=1.1, ls=(0, (4, 3)))
a.set_xticks(range(2010, 2026, 3)); a.set_ylabel("surface events per day"); a.set_title("Whole catalog: grows with the network", loc="left", fontsize=13, fontweight="bold", color=INK); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
b = fig.add_axes([0.56, 0.2, 0.4, 0.55]); r0 = B["A"]["0 as is"]["rate"]; ys = sorted(int(k) for k in r0)
b.plot(ys, [r0[str(y)] for y in ys], color=INK, lw=2.6, marker="o"); b.set_ylim(0, 3.5); b.set_xticks(range(2010, 2026, 3))
b.set_ylabel("surface events per day"); b.set_title("Sensor-stable RCS + LO2 count", loc="left", fontsize=13, fontweight="bold", color=INK); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.annotate("a drop after 2022:\nreal, or measurement?", xy=(2022, r0["2022"]), xytext=(2013.5, 0.6), fontsize=12, color=BAD, arrowprops=dict(arrowstyle="->", color=BAD))
fig.text(0.04, 0.1, "Each station addition (dashed) lifts the whole-catalog count. A fair trend needs a fixed instrument set: two stations that recorded\n"
         "the whole 16 years with the same sensor, counting events both detect above LO2's completeness.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "Right: data/trends/su_budget.json ('as is'); trend_usable column of the final catalog. src/trends/su_budget.py.")
fig.savefig(f"{OUT}/2_raw_counts.png"); plt.close(fig)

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

# ---------- 4: sides (own script, maps of all 8 sides) ----------
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_s4.py").read())

# ---------- 5: weather + 5b: weather reach (own script, maps) ----------
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_s5.py").read())
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_s5m.py").read())

# ---------- 6: summary ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What the trends say", "Seasons yes, a 15-year change not detectable, and a lesson about machine-learning catalogs")
cols3 = [("Seasons", GOOD, "• Surface events follow the year:\n  lowest in July; summit peaks in\n  March, glacier snouts in\n  September–October\n• Earthquake counts vary too,\n  with a different shape"),
         ("15 years", SU, "• Surface events: ×0.88 over\n  2010–25, range [0.65–1.08]:\n  no significant change\n• Daily weather barely moves\n  the rate; warming predicts ×1.00\n• No side of the mountain changes\n  once the station set is fixed"),
         ("The lesson", BAD, "• Raw counts grow with stations\n• A step in 2022 came from the\n  model's training years, one\n  station's hum and three bad\n  months, not the mountain\n• Trends from ML catalogs need a\n  fixed instrument set and checks\n  for every processing change")]
for k, (t1, col, body) in enumerate(cols3):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.12, 0.29, 0.66, TINT)
    fig.patches.append(FancyBboxPatch((x0, 0.765), 0.29, 0.012, boxstyle="square,pad=0", transform=fig.transFigure, color=col, lw=0))
    fig.text(x0 + 0.018, 0.74, t1, fontsize=15, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "data/trends (trend analyses).")
fig.savefig(f"{OUT}/6_summary.png"); plt.close(fig)
print("ok")
