import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch11_precursors"; P = f"{R0}/data/precursors"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, AMB, BAD, TINT, GOOD, PUR = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a", "#7a5cc7"
TC = {"rock fall": "#8a5a2b", "ice fall": "#2ab0c9", "avalanche": "#9db9e0", "debris flow": "#c47a12", "large su": SU, "unknown": MUTED}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="PRECURSORS"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def dots(a, labels, vals, n95, colors=None, xlim=(0.6, 2.4)):
    """Horizontal dot plot: grey bar from 1 to the random 95%, dot = observed (filled if above)."""
    y = np.arange(len(labels))[::-1]
    for yy, v, q, col in zip(y, vals, n95, colors or [INK] * len(vals)):
        a.add_patch(Rectangle((min(1, q), yy - 0.18), abs(q - 1), 0.36, color="#e3e2dc", lw=0))
        a.plot([q, q], [yy - 0.25, yy + 0.25], color=MUTED, lw=1.5)
        a.scatter([v], [yy], s=150, color=col if v > q else "white", edgecolor=col, lw=2.2, zorder=3)
        a.text(v + (xlim[1] - xlim[0]) * 0.025, yy + 0.02, f"×{v:.2f}", fontsize=11.5, va="center", color=INK if v > q else MUTED, fontweight="bold" if v > q else None)
    a.axvline(1, color=INK2, lw=1); a.set_yticks(y, labels, fontsize=12); a.set_xlim(*xlim); a.set_ylim(-0.7, len(labels) - 0.3)
    a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.spines["left"].set_visible(False); a.tick_params(axis="y", length=0)
ST = json.load(open(f"{P}/stack.json")); MG = json.load(open(f"{P}/mags.json")); DT = json.load(open(f"{P}/detect.json"))
WH = json.load(open(f"{P}/where.json")); SM = json.load(open(f"{P}/storm.json")); WE = json.load(open(f"{P}/weather.json")); HE = json.load(open(f"{R0}/data/helens/stack.json"))
NS = ST["stats"]["near source"]
NOTE = "Filled dot = above the random 95% (grey band from ×1 to that value); open dot = within chance."

# ---------- 1: question ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Do big surface events announce themselves?", "Before big rock falls, ice falls, avalanches and debris flows, are there more small surface events nearby than usual?")
a = fig.add_axes([0.05, 0.5, 0.9, 0.22]); a.set_xlim(-33, 1.5); a.set_ylim(0, 1); a.axis("off")
a.add_patch(Rectangle((-31, 0.35), 30, 0.3, color="#e3e2dc", lw=0)); a.text(-16, 0.5, "background: the month before (days −31 to −1)", ha="center", va="center", fontsize=12.5, color=INK)
a.add_patch(Rectangle((-0.6, 0.35), 0.6, 0.3, color=SU, lw=0)); a.text(-1.0, 0.82, "windows: 1 h, 6 h, 24 h, 7 d, ending 2 min before →", ha="right", fontsize=11.5, color=SU, fontweight="bold")
a.plot([0, 0], [0.2, 0.85], color=BAD, lw=3); a.text(0.15, 0.1, "big event", fontsize=12, color=BAD, fontweight="bold")
cards = [("The big events", f"{NS['all']['all targets']['n_targets']} with a location: 14 rock\nfalls, 9 ice falls, 13 snow avalanches,\n4 debris flows, 78 unknown type\n(ESEC, park flow log) + our 150\nlargest surface events"),
         ("What we count", "small surface events within 3 km of the\nbig one, compared with the month before:\na ratio of ×1 means nothing changed"),
         ("Against chance", "2,000 random times in the same months\n(no big event within 3 days), same\nrecipe: gives the random 95% range")]
for k, (t1, body) in enumerate(cards):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.12, 0.29, 0.33, TINT)
    fig.text(x0 + 0.015, 0.425, t1, fontsize=14, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.015, 0.37, body, fontsize=12, color=INK2, va="top", linespacing=1.4)
foot(fig, "Isolated = no other big event in the 7 days before (removes series of collapses counting each other). src/precursors/precursors.py; targets data/precursors/targets.csv.")
fig.savefig(f"{OUT}/1_question.png"); plt.close(fig)

# ---------- 2: result ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Yes: small events pick up before big rock and ice failures", "Small surface events within 3 km before the big event, as a multiple of the month before")
a = fig.add_axes([0.14, 0.24, 0.32, 0.5]); iso = MG["isolated"]["all targets"]
dots(a, ["last hour", "last 24 h", "last 7 days"], [iso["1 h"]["count"], iso["24 h"]["count"], iso["7 d"]["count"]], [iso["1 h"]["count_95"], iso["24 h"]["count_95"], iso["7 d"]["count_95"]], [SU] * 3, (0.8, 1.6))
a.set_title(f"All {iso['n']} isolated big events\n(small events ≥ M −0.1)", loc="left", fontsize=13, fontweight="bold", color=INK)
b = fig.add_axes([0.62, 0.24, 0.33, 0.5]); A = NS["all"]; kinds = ["rock fall", "ice fall", "large su", "debris flow", "avalanche"]
lab = {"rock fall": "rock falls", "ice fall": "ice falls", "large su": "our largest su", "debris flow": "debris flows", "avalanche": "snow avalanches"}
dots(b, [f"{lab[k]} ({A[k]['n_targets']})" for k in kinds], [A[k]["1 h"]["ratio"] for k in kinds], [A[k]["1 h"]["null_95"] for k in kinds], [TC[k] for k in kinds], (0.5, 2.6))
b.set_title("Last hour, by type of big event", loc="left", fontsize=13, fontweight="bold", color=INK)
fig.text(0.04, 0.13, "Rock and ice failures show the clearest rise (×2 in the last hour); snow avalanches none; debris flows too few to tell.\n"
         "The rise is in the number of small events, not their size.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, NOTE + " Right: all events (10 of 14 rock falls are in series). mags.json, stack.json.")
fig.savefig(f"{OUT}/2_result.png"); plt.close(fig)

# ---------- 3: timeline ----------
T = [t for t in ST["timelines"] if t["kind"] in ("rock fall", "ice fall")]; ed = np.array(ST["timeline_edges"])
cnt = np.sum([t["counts"] for t in T], 0); bg = np.sum([t["bg_per_2h"] for t in T])
mid = (ed[:-1] + ed[1:]) / 2; r = cnt / bg
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The last week before rock and ice failures", f"Small surface events within 3 km, stacked over {len(T)} rock and ice falls, 2-hour bins, as a multiple of each one's month before")
a = fig.add_axes([0.07, 0.2, 0.88, 0.55])
a.bar(mid, r, width=(ed[1] - ed[0]) * 0.9, color=["#8a5a2b" if m < 0 else "#d9c9b6" for m in mid])
k = np.ones(6) / 6; sm = np.convolve(r, k, mode="same"); a.plot(mid, sm, color=INK, lw=2, label="12-hour running mean")
a.axhline(1, color=INK2, lw=1); a.axvline(0, color=BAD, lw=2.5); a.text(0.05, a.get_ylim()[1] * 0.95, "big event", color=BAD, fontsize=12, fontweight="bold", va="top")
a.set_xlim(-7, 1); a.set_xlabel("days relative to the big event"); a.set_ylabel("small events / usual rate"); a.legend(frameon=False, fontsize=11.5, loc="upper left")
a.grid(axis="y", color=GRID); a.set_axisbelow(True)
fig.text(0.04, 0.1, "Bars after zero include the big event's own aftershock-like activity. Many of these failures come in series, so this picture mixes\n"
         "build-up and earlier collapses; the isolated and random-time tests on the other slides are the fair ones.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "data/precursors/stack.json (timelines: rock and ice falls from ESEC and the park flow log).")
fig.savefig(f"{OUT}/3_timeline.png"); plt.close(fig)

# ---------- 4: real? ----------
C = DT["cuts"]; cuts = ["-0.1", "0.1", "0.3", "0.5"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Real, or just easier to hear?", "If the network simply heard small events better before big ones, the rise would vanish when only bigger small events are counted")
a = fig.add_axes([0.07, 0.2, 0.42, 0.52]); x = np.arange(4); w = 0.36
for j, (win, col) in enumerate((("24 h", SU), ("7 d", MUTED))):
    vals = [C[c][win]["ratio"] for c in cuts]; q = [C[c][win]["random_95"] for c in cuts]
    a.bar(x + (j - 0.5) * w, vals, w, color=col, label=f"last {win}")
    for xx, v, qq in zip(x + (j - 0.5) * w, vals, q):
        a.plot([xx - w / 2, xx + w / 2], [qq, qq], color=BAD, lw=2); a.text(xx, v + 0.01, f"{v:.2f}", ha="center", fontsize=10.5)
a.set_xticks(x, [f"M ≥ {float(c):+.1f}" for c in cuts]); a.set_ylim(0.9, 1.4); a.axhline(1, color=INK2, lw=1)
a.plot([], [], color=BAD, lw=2, label="random 95%"); a.legend(frameon=False, fontsize=11, loc="upper right")
a.set_ylabel("small events / month before"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_title("Counting only bigger small events", loc="left", fontsize=13.5, fontweight="bold", color=INK)
t = fig.add_axes([0.56, 0.2, 0.42, 0.55]); t.axis("off")
t.text(0, 1.0, "Three checks", fontsize=15, fontweight="bold", color=INK, va="top")
hh = DT["hearing"]
t.text(0, 0.9, f"• Completeness unchanged: M {DT['mc']['before']:.2f} in the week\n  before and in the month before.\n\n• A small event of M 0.2–0.5 is seen by\n  {hh['before']:.0f} stations before, {hh['month']:.0f} in the month before.\n\n"
       "• The 24-h rise stays at every cut (blue bars,\n  all above red). The 7-day rise and the\n  b-value rise appear only with the smallest\n  events: not proven.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "148 isolated big events. data/precursors/detect.json (src/precursors/precursor_detect.py).")
fig.savefig(f"{OUT}/4_real.png"); plt.close(fig)

# ---------- 5: local? ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Local in the last hour, mountain-wide over a day", "Before 118 isolated rock & ice failures: rise in events by distance from the failure")
rows = [("su 0-3 km", "surface events 0–3 km", SU), ("su 3-6 km", "surface events 3–6 km", "#7fb0ea"), ("su 6-15 km", "surface events 6–15 km", "#c6daf3"),
        ("other 8-99 km", "other events, far stations", MUTED), ("other: noise", "noise detections", "#c9c8c1")]
for k, win in enumerate(["1 h", "6 h", "24 h"]):
    a = fig.add_axes([0.2 + k * 0.27, 0.22, 0.22, 0.5])
    dots(a, [r_[1] for r_ in rows] if k == 0 else [""] * len(rows), [WH[r_[0]][win]["ratio"] for r_ in rows], [WH[r_[0]][win]["random_95"] for r_ in rows], [r_[2] if r_[2] not in ("#c6daf3", "#c9c8c1") else INK2 for r_ in rows], (0.6, 1.7))
    a.set_title(f"last {win}", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.13, f"In the last hour only events right at the source rise (near / far ×{WH['near_over_far']['1 h']['ratio']:.2f}, above the random {WH['near_over_far']['1 h']['random_95']:.2f}).\n"
         "Over 6–24 h events farther away, at far stations and even noise detections rise too: something broader is going on.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, NOTE + " data/precursors/where.json.")
fig.savefig(f"{OUT}/5_local.png"); plt.close(fig)

# ---------- 6: weather ----------
RI = SM["rock & ice"]; M_ = WE["matched"]; W_ = WE["weather"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Is it just the weather?", "Rain, freeze-thaw, storms and warm spells can trigger both small events and big failures")
a = fig.add_axes([0.2, 0.22, 0.27, 0.5])
lab = [("gust_mean", "mean gust (m/s)"), ("gust_max", "max gust (m/s)"), ("t_anom", "temperature anomaly (°C)"), ("precip", "precipitation (mm)"), ("snow", "snowfall (cm)")]
y = np.arange(len(lab))[::-1]
for yy, (k_, nm) in zip(y, lab):
    d = W_[k_]; lo, hi = d["random_05"], d["random_95"]; sc = max(abs(hi - lo), 1e-6)
    a.add_patch(Rectangle((0, yy - 0.18), 1, 0.36, color="#e3e2dc", lw=0)); f_ = (d["failures"] - lo) / sc
    a.scatter([f_], [yy], s=150, color=SU, zorder=3); a.text(1.06, yy, f"{d['failures']:.1f} (random {d['random']:.1f})", fontsize=10.5, va="center", color=INK2)
a.set_yticks(y, [l_[1] for l_ in lab], fontsize=11.5); a.set_xticks([0, 1], ["random 5%", "random 95%"], fontsize=10); a.set_xlim(-0.3, 2.2); a.spines["left"].set_visible(False)
a.set_title("The 24 h before failures (ERA5)", loc="left", fontsize=13.5, fontweight="bold", color=INK)
b = fig.add_axes([0.68, 0.22, 0.29, 0.5])
rr = [("su 0-3 km", "1 h", "near, 1 h"), ("su 0-3 km", "6 h", "near, 6 h"), ("su 0-3 km", "24 h", "near, 24 h"), ("other 8-99 km", "6 h", "far stations, 6 h"), ("other: noise", "6 h", "noise, 6 h")]
dots(b, [r_[2] for r_ in rr], [M_[r_[0]][r_[1]]["ratio"] for r_ in rr], [M_[r_[0]][r_[1]]["matched_95"] for r_ in rr], [SU, SU, SU, INK2, INK2], (0.6, 1.7))
b.set_title("Against same-weather random times", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.12, f"Failures came on ordinary days (all within the random range); wet days {RI['weather']['wet_share']:.0%} vs {RI['weather']['wet_share_random']:.0%} random, freeze-thaw {RI['weather']['freeze_thaw']:.0%} vs {RI['weather']['freeze_thaw_random']:.0%}.\n"
         "Compared with times of matching weather, every rise stays: weather does not explain it.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "ERA5 hourly at the summit grid point (25 km cells: misses summit wind and slope-scale warming). data/precursors/weather.json, storm.json.")
fig.savefig(f"{OUT}/6_weather.png"); plt.close(fig)

# ---------- 7: St Helens ----------
H = HE["6"]; hk = [("isolated|largest PNSN su", "largest PNSN surface events"), ("isolated|avalanche", "snow avalanches"), ("isolated|debris flow / lahar", "debris flows / lahars")]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A second volcano: Mount St Helens", "Same test with 5 crater stations, 2010–2025 (no locations: events seen at ≥ 2 stations, SNR ≥ 6)")
for k, (key, nm) in enumerate(hk):
    a = fig.add_axes([0.2 + k * 0.28, 0.28, 0.22, 0.42]); d = H[key]; wins = ["1 h", "6 h", "24 h", "7 d"]
    dots(a, [f"last {w_}" for w_ in wins] if k == 0 else [""] * 4, [d[w_]["ratio"] for w_ in wins], [d[w_]["random_95"] for w_ in wins], [SU if k == 0 else (TC["avalanche"] if k == 1 else TC["debris flow"])] * 4, (0.6, 3.2))
    a.set_title(f"{nm} ({d['n']})", loc="left", fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.04, 0.17, "Before the largest surface events the rise repeats (×1.28 in 1 h, ×1.30 over 6 h). Avalanches rise strongly, but so does everything\n"
         "else on those days: a storm signal, not a build-up. Debris flows: no rise. Without locations, 'local' cannot be tested here.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, NOTE + " Isolated targets. data/helens/stack.json (src/helens/helens.py).")
fig.savefig(f"{OUT}/7_helens.png"); plt.close(fig)

# ---------- 8: summary ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What we can say", "Precursors before big surface events at Rainier, tested against chance, hearing, distance and weather")
cols3 = [("Holds", GOOD, "• More small events in the last day\n  before big rock & ice failures\n  (×1.29 in 24 h, isolated events)\n• Not better hearing: same\n  completeness, same stations\n• The last hour is local (within 3 km)\n• Not weather (ERA5): holds against\n  weather-matched random times\n• Repeats at Mount St Helens"),
         ("Not proven", AMB, "• The week-long rise and the\n  b-value rise (only with the\n  smallest events)\n• Bigger failures building up more\n  (gone once series are removed)\n• Debris flows: too few"),
         ("Open", BAD, "• Why the whole mountain gets\n  busier 6–24 h before\n• Snow avalanches show no build-up\n  (a storm signal at St Helens)\n• Mount Hood next\n• A rise of ×1.3 is a statistical\n  signal, not a warning for one event")]
for k, (t1, col, body) in enumerate(cols3):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.12, 0.29, 0.66, TINT)
    fig.patches.append(FancyBboxPatch((x0, 0.765), 0.29, 0.012, boxstyle="square,pad=0", transform=fig.transFigure, color=col, lw=0))
    fig.text(x0 + 0.018, 0.74, t1, fontsize=15, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Claims ledger C61, C64–C69; dashboard https://claude.ai/artifact/E2g6mDwtoxDhZdx6Se4CSM.")
fig.savefig(f"{OUT}/8_summary.png"); plt.close(fig)
print("ok")
