import json, re, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/v1_explosions"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
BLAST, PX, PXS, SU = "#0b0b0b", "#1baf7a", "#eb6834", "#2a78d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.94, t, fontsize=24, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.875, s, fontsize=15, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.025, t, fontsize=11.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"
D = json.load(open("px_data.json"))
b, x, xs, su = D["pnsn_px"], D["v1_px"], D["v1_px_summit"], D["v1_su"]
SER = [(b, "PNSN explosions (real blasts)", BLAST, "-", 2.6), (x, "v1 px, all", PX, "-", 2.2), (xs, "v1 px located within 5 km of the summit", PXS, "-", 2.2), (su, "v1 surface events", SU, (0, (4, 3)), 1.6)]

# ---- 1: hour ----
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Real blasts keep working hours; v1 explosions do not", "Share of events in each local (Pacific) hour, 2010–2025")
ax = fig.add_axes([0.07, 0.15, 0.62, 0.64])
ax.axvspan(8, 17.99, color="#f3f2ee", lw=0)
h = np.arange(24)
for d, lab, col, ls, lw in SER: ax.plot(h, d["hour"], color=col, ls=ls, lw=lw, marker="o" if col == BLAST else None, ms=5)
ax.axhline(1 / 24, color=MUTED, lw=1, ls=":"); ax.text(23.4, 1 / 24 + 0.004, "even spread", ha="right", fontsize=11.5, color=MUTED)
ax.text(13, 0.165, "8 am – 6 pm", ha="center", fontsize=12.5, color=INK2)
ax.set_xticks([0, 3, 6, 9, 12, 15, 18, 21], ["0h", "3h", "6h", "9h", "noon", "15h", "18h", "21h"]); ax.set_xlim(0, 23)
ax.yaxis.set_major_formatter(lambda v, _: pc(v)); ax.set_ylabel("share of events"); ax.grid(axis="x", visible=False)
t = fig.add_axes([0.73, 0.15, 0.25, 0.64]); t.axis("off")
t.text(0, 0.98, "Share between 8 am and 6 pm", fontsize=14.5, fontweight="bold", color=INK, va="top")
for i, (d, lab, col, ls, lw) in enumerate(SER):
    y = 0.84 - i * 0.19
    t.text(0, y, pc(d["day"]), fontsize=30, fontweight="bold", color=col, va="top")
    t.text(0, y - 0.085, lab, fontsize=11.5, color=INK2, va="top", wrap=True)
t.text(0, 0.06, "with no clock at all: 42%", fontsize=12, color=MUTED, va="top")
foot(fig, f"PNSN: {b['n']:,} explosions, any distance. v1: {x['n']:,} px and {su['n']:,} su detections; {xs['n']:,} px located within 5 km of the summit.")
fig.savefig(f"{OUT}/1_hour.png"); plt.close(fig)

# ---- 2: weekday ----
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Real blasts stop at weekends; v1 explosions do not", "Share of events on each day of the week (local time)")
ax = fig.add_axes([0.07, 0.15, 0.62, 0.64])
days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]; xx = np.arange(7); w = 0.2
for i, (d, lab, col, ls, lw) in enumerate(SER):
    ax.bar(xx + (i - 1.5) * w, d["wday"], w * 0.9, color=col, label=lab)
ax.axhline(1 / 7, color=MUTED, lw=1, ls=":"); ax.text(6.45, 1 / 7 + 0.005, "even spread", ha="right", fontsize=11.5, color=MUTED)
ax.set_xticks(xx, days); ax.set_yticks([0, .05, .10, .15, .20]); ax.yaxis.set_major_formatter(lambda v, _: pc(v)); ax.set_ylabel("share of events"); ax.grid(axis="x", visible=False)
t = fig.add_axes([0.73, 0.15, 0.25, 0.64]); t.axis("off")
t.text(0, 0.98, "Share on Monday – Friday", fontsize=14.5, fontweight="bold", color=INK, va="top")
for i, (d, lab, col, ls, lw) in enumerate(SER):
    y = 0.84 - i * 0.19
    t.text(0, y, pc(d["weekday"]), fontsize=30, fontweight="bold", color=col, va="top")
    t.text(0, y - 0.085, lab, fontsize=11.5, color=INK2, va="top")
t.text(0, 0.06, "with no clock at all: 71% (5 of 7 days)", fontsize=12, color=MUTED, va="top")
foot(fig, "Same events as the hour figure.")
fig.savefig(f"{OUT}/2_weekday.png"); plt.close(fig)

# ---- 3: map ----
s = open("/home/ak287/pnw_seismic_event_detection/dashboard/rainier_atlas.html").read()
G = json.loads(re.search(r'id="d-json">(.*?)</script>', s, re.S).group(1))["geo"]
SL, SO = G["summit"]; WORLD = 256 * 2 ** G["z"]
mx = lambda lon: (np.asarray(lon) + 180) / 360 * WORLD - G["x0"] * 256
def my(lat):
    r = np.radians(np.asarray(lat)); return (1 - np.log(np.tan(r) + 1 / np.cos(r)) / np.pi) / 2 * WORLD - G["y0"] * 256
base = Image.open("/home/ak287/pnw_seismic_event_detection/dashboard/web/basemap_light.jpg").convert("L")
kmpx = 156543.03 * np.cos(np.radians(SL)) / 2 ** G["z"] / 1000
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
V = np.array(D["v1_px_xy"]); Q = np.array(D["pnsn_px_xy"])
head(fig, "v1 explosions sit on the volcano; real blasts are far from it", f"{len(V):,} located v1 px and the PNSN explosions inside the map")
ax = fig.add_axes([0.03, 0.08, 0.5, 0.74])
ax.imshow(base, cmap="gray", vmin=-60, vmax=330, extent=(0, base.width, base.height, 0), interpolation="bilinear")
ax.set_xlim(0, base.width); ax.set_ylim(base.height, 0); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
ax.hexbin(mx(V[:, 1]), my(V[:, 0]), gridsize=110, bins="log", cmap=matplotlib.colors.LinearSegmentedColormap.from_list("g", ["#c6efdf", "#1baf7a", "#0b5e40"]), mincnt=2, alpha=0.9, linewidths=0, zorder=3)
inb = (Q[:, 1] > -122.45) & (Q[:, 1] < -121.05) & (Q[:, 0] > 46.45) & (Q[:, 0] < 47.25)
ax.scatter(mx(Q[inb, 1]), my(Q[inb, 0]), marker="*", s=150, c=BLAST, edgecolors="#ffffff", linewidths=0.8, zorder=6)
cx, cy = float(mx(SO)), float(my(SL))
for k in (5, 20, 40):
    ax.add_patch(plt.Circle((cx, cy), k / kmpx, fill=False, ls=(0, (4, 3)), lw=1, color=INK2, zorder=4)); ax.text(cx + 4, cy - k / kmpx - 8, f"{k} km", fontsize=11, color=INK, zorder=6)
ax.plot(cx, cy, marker="+", ms=14, mew=2, color=INK, zorder=7)
ax.scatter([], [], marker="h", s=90, c=PX, label="v1 px (located)"); ax.scatter([], [], marker="*", s=150, c=BLAST, label="PNSN explosion")
ax.legend(loc="upper right", fontsize=12, framealpha=0.92)
t = fig.add_axes([0.58, 0.12, 0.4, 0.7]); t.axis("off")
vd, qd = D["v1_px_dist"], D["pnsn_px_dist"]
t.text(0, 0.97, pc(vd["within5"] / vd["n"]), fontsize=40, fontweight="bold", color=PX, va="top")
t.text(0, 0.8, f"of located v1 px are within 5 km of the summit\n({vd['within5']:,} events; median {vd['median']:.1f} km).\nNobody blasts on the summit.", fontsize=14, color=INK2, va="top")
t.text(0, 0.5, f"{qd['min']:.0f} km", fontsize=40, fontweight="bold", color=BLAST, va="top")
t.text(0, 0.33, f"from the summit to the nearest PNSN explosion;\nonly {qd['within20']} of {qd['n']:,} are within 20 km\n(median {qd['median']:.0f} km: quarries and road work).", fontsize=14, color=INK2, va="top")
foot(fig, f"PNSN explosions 2010–2025 inside the map: {int(inb.sum())}. Map spans about 107 × 89 km; rings at 5, 20 and 40 km from the summit (+).")
fig.savefig(f"{OUT}/3_map.png"); plt.close(fig)

# ---- 4: mixing ----
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, f"At most a few percent of v1 explosions can be real blasts", "If a share f of v1 px were blasts and the rest behaved like surface events, how often would they fall in working hours?")
ax = fig.add_axes([0.08, 0.15, 0.55, 0.64])
f = np.linspace(0, 1, 101); y = f * b["work"] + (1 - f) * su["work"]
ax.plot(f, y, color=INK2, lw=2)
fo = (x["work"] - su["work"]) / (b["work"] - su["work"])
ax.scatter([0, 1], [su["work"], b["work"]], s=90, c=[SU, BLAST], zorder=4)
ax.text(0.02, su["work"] - 0.1, f"all like surface events\n{pc(su['work'])} in working hours", fontsize=12, color=SU)
ax.text(0.98, b["work"] - 0.02, f"all real blasts\n{pc(b['work'])}", fontsize=12, color=BLAST, ha="right", va="top")
ax.axhline(x["work"], color=PX, lw=1.5, ls=(0, (4, 3))); ax.plot([fo, fo], [0, x["work"]], color=PX, lw=1.5, ls=(0, (4, 3)))
ax.scatter([fo], [x["work"]], s=140, c=PX, zorder=5, edgecolors="#ffffff", linewidths=1.5)
ax.text(fo + 0.03, x["work"] + 0.03, f"v1 px: {pc(x['work'])} in working hours\n→ only about {100 * fo:.0f}% blasts", fontsize=13.5, color=PX, fontweight="bold")
ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.xaxis.set_major_formatter(lambda v, _: pc(v)); ax.yaxis.set_major_formatter(lambda v, _: pc(v))
ax.set_xlabel("share of v1 px that are real blasts (f)"); ax.set_ylabel("share in working hours (Mon–Fri, 8 am–6 pm)")
fd = (x["day"] - su["day"]) / (b["day"] - su["day"]); fw = (x["weekday"] - su["weekday"]) / (b["weekday"] - su["weekday"])
t = fig.add_axes([0.68, 0.15, 0.3, 0.64]); t.axis("off")
t.text(0, 0.97, "Three clocks, one answer", fontsize=15, fontweight="bold", color=INK, va="top")
for i, (lab, v) in enumerate([("hour of day", fd), ("weekday", fw), ("working hours", fo)]):
    t.text(0, 0.83 - i * 0.12, f"{lab}:", fontsize=13.5, color=INK2, va="top"); t.text(0.62, 0.83 - i * 0.12, f"{100 * v:.0f}% blasts", fontsize=13.5, color=PX, fontweight="bold", va="top")
n0, n1 = int(min(fd, fw, fo) * x["n"]), int(max(fd, fw, fo) * x["n"])
t.text(0, 0.42, f"Of {x['n']:,} v1 px, only about\n{n0:,} – {n1:,} behave like blasts.\nThe other ~{1 - max(fd, fw, fo):.0%} are something else.", fontsize=14, color=INK, va="top")
foot(fig, "Baseline 'not a blast' = the clock of v1 surface events (close to an even spread). Blast clock from 6,587 analyst-confirmed PNSN explosions.")
fig.savefig(f"{OUT}/4_how_many.png"); plt.close(fig)

# ---- 5: summary ----
V2 = json.load(open("fig_data.json"))
pxr = [r for r in V2["classes"] if r["cls"] == "px"][0]
found, aspx = pxr["found"], pxr["labelled"][2]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "v1 finds real blasts, but most v1 explosions are not blasts", "Two different questions, two very different answers")
ax = fig.add_axes([0.25, 0.18, 0.36, 0.58])
vals = [(f"PNSN explosions (≤ 100 km)\nthat v1 found and called px", found * aspx, BLAST), ("v1 px that behave\nlike blasts", fo, PX)]
for i, (lab, v, col) in enumerate(vals):
    ax.barh(i, 1, 0.55, color="#f3f2ee"); ax.barh(i, v, 0.55, color=col)
    ax.text(v + 0.02, i, pc(v), va="center", fontsize=26, fontweight="bold", color=col)
ax.set_yticks([0, 1], [v[0] for v in vals], fontsize=13.5); ax.invert_yaxis(); ax.set_xlim(0, 1); ax.set_xticks([]); ax.grid(False)
for sp in ("bottom", "left"): ax.spines[sp].set_visible(False)
t = fig.add_axes([0.66, 0.18, 0.32, 0.58]); t.axis("off")
t.text(0, 0.97, "What this means", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.86, f"• Recall is fine: real blasts mostly end up\n  in px ({pc(found)} found, {pc(aspx)} of those called px).\n"
                f"• Precision is not: ~{100 * fo:.0f}% of v1 px have a blast's\n  clock, and most are located on the volcano.\n"
                "• So any v1 px count, map or trend is\n  mostly not about blasts.", fontsize=13.5, color=INK2, va="top", linespacing=1.5)
t.text(0, 0.22, "Next question: what are they?", fontsize=15, fontweight="bold", color=PX, va="top")
foot(fig, "Top bar: luck-corrected match of PNSN explosions to v1 (v1 vs PNSN figures). Bottom bar: working-hours clock, previous figure.")
fig.savefig(f"{OUT}/5_summary.png"); plt.close(fig)
print("ok", round(fo, 3), round(fd, 3), round(fw, 3), n0, n1)
