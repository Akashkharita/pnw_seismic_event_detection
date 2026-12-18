import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
D = json.load(open("fig_data.json"))
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/v1_vs_pnsn"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "eq": "#eb6834", "px": "#1baf7a"}
NAME = {"su": "Surface events", "eq": "Earthquakes", "px": "Explosions"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, title, sub):
    fig.text(0.04, 0.94, title, fontsize=24, fontweight="bold", color=INK, va="top")
    fig.text(0.04, 0.875, sub, fontsize=15, color=INK2, va="top")
def foot(fig, txt):
    fig.text(0.04, 0.025, txt, fontsize=11.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"

# ---------- 1. matching ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How a PNSN event is matched to a v1 event", "v1 stores the start of its 100 s detection window, so its time comes before the shaking")
a = fig.add_axes([0.06, 0.60, 0.88, 0.2]); a.set_xlim(-160, 60); a.set_ylim(0, 3); a.axis("off")
a.add_patch(plt.Rectangle((-80, 1.75), 100, 0.8, fc="#cde2fb", ec=COL["su"], lw=1.5))
a.text(-30, 2.15, "v1 detection window (100 s)", ha="center", va="center", fontsize=14, color=INK)
a.plot([-80, -80], [1.55, 2.75], color=INK, lw=2); a.text(-80, 2.95, "v1 event time", ha="center", va="bottom", fontsize=13, color=INK)
a.plot([0], [2.15], marker="*", ms=26, color="#eda100", mec=INK, mew=1); a.text(0, 2.95, "PNSN arrival", ha="center", va="bottom", fontsize=13, color=INK)
a.annotate("", xy=(-110, 0.9), xytext=(0, 0.9), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.8))
a.text(-55, 0.45, "search: any v1 event starting up to 110 s before the arrival", ha="center", fontsize=13.5, color=INK2)
b = fig.add_axes([0.08, 0.13, 0.86, 0.38])
h = D["dt_eq_near"]; e = np.array(h["edges"]); v = np.array(h["per_event"]); c = e[:-1] + 5
bg = v[np.abs(c) >= 200].mean()
b.axvspan(-110, 0, color="#cde2fb", alpha=0.55, lw=0)
b.bar(c, v, width=8, color=[COL["su"] if -110 <= x <= 0 else "#b9b8b2" for x in c], edgecolor="none")
b.axhline(bg, color=INK, lw=1.4, ls=(0, (4, 3)))
b.annotate("chance level: v1 events\nunrelated to the PNSN event", xy=(250, bg), xytext=(250, 0.16), ha="center", fontsize=12.5, color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=1.2))
b.text(5, v.max() * 0.9, "real matches pile up\n10–100 s before the arrival", ha="left", fontsize=12.5, color=COL["su"], fontweight="bold")
b.set_xlim(-300, 300); b.set_xlabel("v1 event time minus PNSN arrival (s)"); b.set_ylabel("v1 events per PNSN event\nper 10 s")
b.text(-295, v.max() * 1.12, f"{h['n']:,} PNSN earthquakes within 20 km", fontsize=12.5, color=INK2, va="top"); b.set_ylim(0, v.max() * 1.15)
foot(fig, "Arrival = PNSN origin time + P travel time (surface events: origin time). Search window −110 to 0 s; the v1 event nearest −45 s is taken.")
fig.savefig(f"{OUT}/1_matching.png"); plt.close(fig)

# ---------- 2. chance ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "v1 is busy, so some matches are luck: we subtract them", "Match rate at the real PNSN times, at times shifted by ±30 and ±60 min (luck only), and what is left")
ax = fig.add_axes([0.07, 0.14, 0.55, 0.66])
cls = D["classes"]; x = np.arange(len(cls)); w = 0.26
for i, r in enumerate(cls):
    k = r["cls"]
    ax.bar(i - w, r["observed"], w * 0.92, color=INK2); ax.bar(i, r["chance"], w * 0.92, color="#b9b8b2"); ax.bar(i + w, r["found"], w * 0.92, color=COL[k])
    for dx, val in ((-w, r["observed"]), (0, r["chance"]), (w, r["found"])):
        ax.text(i + dx, val + 0.015, pc(val), ha="center", fontsize=13, color=INK, fontweight="bold" if dx == w else None)
    lo, hi = r["found_ci"]; ax.plot([i + w, i + w], [lo, hi], color=INK, lw=1.5)
ax.set_xticks(x, [f"{NAME[r['cls']]}\n(n = {r['n']:,})" for r in cls]); ax.set_ylim(0, 1.2); ax.set_yticks([0, .2, .4, .6, .8, 1]); ax.yaxis.set_major_formatter(lambda v, _: pc(v)); ax.grid(axis="x", visible=False)
ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=INK2), plt.Rectangle((0, 0), 1, 1, color="#b9b8b2"), plt.Rectangle((0, 0), 1, 1, color=MUTED)],
          labels=["at real time", "at shifted time (luck)", "found by v1 (in colour)"], loc="upper left", ncol=3, frameon=False, fontsize=12, handlelength=1.2, columnspacing=1.2)
su = cls[0]
t = fig.add_axes([0.66, 0.14, 0.3, 0.66]); t.axis("off")
t.text(0, 0.98, "The correction", fontsize=17, fontweight="bold", color=INK, va="top")
t.text(0, 0.88, "found = (real − luck) / (1 − luck)", fontsize=13.5, color=INK, va="top", family="DejaVu Sans Mono")
t.text(0, 0.76, f"Surface events:\n({pc(su['observed'])} − {pc(su['chance'])}) / (100% − {pc(su['chance'])}) = {pc(su['found'])}", fontsize=14, color=COL["su"], va="top")
t.text(0, 0.55, "Like correcting a multiple-choice test\nfor lucky guesses.", fontsize=13.5, color=INK2, va="top")
t.add_patch(FancyBboxPatch((0, 0.12), 1, 0.24, boxstyle="round,pad=0.02", fc="#f3f2ee", ec=AX, transform=t.transAxes))
t.text(0.04, 0.32, "Check on v2", fontsize=14.5, fontweight="bold", color=INK, va="top")
t.text(0.04, 0.23, "PNSN surface events found, 2021–25:\nv2 validation 86%   ·   this method 85%", fontsize=13, color=INK2, va="top")
foot(fig, "Bars on the coloured column: 90% bootstrap range. Earthquakes ≤ 75 km, surface events ≤ 20 km, explosions ≤ 100 km from the summit, 2010–2025.")
fig.savefig(f"{OUT}/2_chance.png"); plt.close(fig)

# ---------- 3. scores ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
S, CI = D["scores"], D["scores_ci"]
head(fig, f"Of the events v1 found, {pc(S['accuracy'])} got the right label (macro F1 {S['macro_f1']:.2f})", "Rows: what PNSN analysts called the event. Columns: what v1 called it. Luck matches removed.")
ax = fig.add_axes([0.16, 0.17, 0.3, 0.53])
M = np.array(D["matrix"]); R = M / M.sum(1, keepdims=True); order = ["su", "eq", "px"]
from matplotlib.colors import LinearSegmentedColormap
cm = LinearSegmentedColormap.from_list("b", ["#f3f7fd", "#9ec5f4", "#2a78d6", "#104281"])
ax.imshow(R, cmap=cm, vmin=0, vmax=1); ax.grid(False)
for i in range(3):
    for j in range(3):
        ax.text(j, i, pc(R[i, j]), ha="center", va="center", fontsize=17, fontweight="bold", color="#ffffff" if R[i, j] > 0.55 else INK)
ax.set_xticks(range(3), ["su", "eq", "px"]); ax.set_yticks(range(3), [f"{NAME[k]}" for k in order]); ax.set_ylabel("PNSN label")
ax.set_xlabel("v1 label"); ax.xaxis.set_label_position("top"); ax.xaxis.tick_top()
for s in ax.spines.values(): s.set_visible(False)
b = fig.add_axes([0.62, 0.17, 0.34, 0.53])
mets = ["precision", "recall", "f1"]; y = np.arange(3)
for j, mname in enumerate(mets):
    for i, k in enumerate(order):
        val = S[mname][i]; lo, hi = CI[f"{mname}_{k}"]
        yy = i * 4 + j
        b.barh(yy, val, 0.8, color=COL[k], alpha=[0.45, 0.7, 1][j])
        b.plot([lo, hi], [yy, yy], color=INK, lw=1.3)
        b.text(0.02, yy, f"{mname if mname != 'f1' else 'F1'}  {val:.2f}", va="center", fontsize=12.5, color="#ffffff" if j else INK, fontweight="bold")
b.set_yticks([1, 5, 9], [NAME[k].replace(" ", "\n") for k in order]); b.invert_yaxis(); b.set_xlim(0, 1); b.grid(axis="y", visible=False)
b.xaxis.set_major_formatter(lambda v, _: f"{v:.1f}")
fig.text(0.04, 0.79, f"Accuracy {S['accuracy']:.2f} [{CI['accuracy'][0]:.2f}–{CI['accuracy'][1]:.2f}]   ·   macro F1 {S['macro_f1']:.2f} [{CI['macro_f1'][0]:.2f}–{CI['macro_f1'][1]:.2f}]", fontsize=15, color=INK, fontweight="bold")
foot(fig, "Labels scored only on events v1 found. Precision depends on the PNSN class mix (13,386 eq, 3,103 su, 1,321 px): the 5% of earthquakes\ncalled su outnumber the su. "
          "Most PNSN su and px were in the classifier's training data, so their scores are partly in-sample. Lines: 90% bootstrap range.")
fig.savefig(f"{OUT}/3_scores.png"); plt.close(fig)

# ---------- 4. distance ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "v1 finds most events near the volcano; far ones are missed", "Share of PNSN events found by v1, and share of those labelled correctly, by distance from the summit")
a1 = fig.add_axes([0.07, 0.16, 0.41, 0.62]); a2 = fig.add_axes([0.56, 0.16, 0.41, 0.62])
for k in order:
    rows = [r for r in D["distance"] if r["cls"] == k]
    xm = [(r["lo"] + r["hi"]) / 2 if r["lo"] > 0 or k != "px" else 27 for r in rows]
    f = [r["found"] for r in rows]; lo = [r["ci"][0] for r in rows]; hi = [r["ci"][1] for r in rows]; cr = [r["correct"] for r in rows]
    a1.fill_between(xm, lo, hi, color=COL[k], alpha=0.15, lw=0); a1.plot(xm, f, "-o", color=COL[k], lw=2, ms=8, mec="#ffffff", mew=1.5)
    a2.plot(xm, cr, "-o", color=COL[k], lw=2, ms=8, mec="#ffffff", mew=1.5)
    p1 = {"su": (9, 0.66), "eq": (60, 0.42), "px": (75, 0.86)}[k]; p2 = {"su": (1, 0.80), "eq": (60, 0.97), "px": (52, 0.52)}[k]
    a1.text(*p1, NAME[k], color=COL[k], fontsize=13, va="center", fontweight="bold")
    a2.text(*p2, NAME[k], color=COL[k], fontsize=13, va="center", fontweight="bold")
for a, t in ((a1, "found by v1"), (a2, "labelled correctly (of found)")):
    a.set_xlim(0, 115); a.set_ylim(0, 1.02); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.set_xlabel("distance from the summit (km)"); a.set_title(t, loc="left", fontsize=15, color=INK, pad=8)
foot(fig, "Points at bin centres (earthquakes 0–10, 10–20, 20–40, 40–75 km; surface events 0–2, 2–5, 5–10 km; explosions 13–40, 40–60, 60–80, 80–100 km).\n"
          "Bins with fewer than 30 events left out. Shading: 90% bootstrap range.")
fig.savefig(f"{OUT}/4_distance.png"); plt.close(fig)

# ---------- 5. magnitude ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Small and distant earthquakes are the ones v1 misses", "Share of PNSN earthquakes found by v1, by PNSN magnitude")
ax = fig.add_axes([0.08, 0.15, 0.78, 0.63])
lab = {"0-20 km": ("within 20 km of the summit", COL["eq"], "-"), "20-75 km": ("20–75 km away", "#8a3a17", "--")}
for band, (txt, col, ls) in lab.items():
    rows = [r for r in D["magnitude"] if r["band"] == band]
    xm = [min(max((r["lo"] + r["hi"]) / 2, -0.25), 2.25) for r in rows]
    f = [max(r["found"], 0) for r in rows]
    ax.fill_between(xm, [max(r["ci"][0], 0) for r in rows], [r["ci"][1] for r in rows], color=col, alpha=0.13, lw=0)
    ax.plot(xm, f, ls, marker="o", color=col, lw=2.2, ms=8, mec="#ffffff", mew=1.5)
    ax.text(*({"0-20 km": (0.25, 0.9), "20-75 km": (0.9, 0.42)}[band]), txt, color=col, fontsize=13.5, va="center", fontweight="bold")
ax.set_xticks([-0.25, 0.25, 0.75, 1.25, 1.75, 2.25], ["< 0", "0–0.5", "0.5–1", "1–1.5", "1.5–2", "≥ 2"]); ax.set_xlim(-0.45, 2.5)
ax.set_ylim(0, 1.02); ax.yaxis.set_major_formatter(lambda v, _: pc(v)); ax.set_xlabel("PNSN magnitude"); ax.grid(axis="x", visible=False)
foot(fig, "PNSN lists magnitudes for earthquakes only. Shading: 90% bootstrap range; luck matches removed.")
fig.savefig(f"{OUT}/5_magnitude.png"); plt.close(fig)
print("done")
