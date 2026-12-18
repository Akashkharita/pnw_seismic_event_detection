import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/v1_assoc_clear"; LR = f"{R0}/data/label_rules"
SP = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; GH = "#8a5cc7"; SHAKE = "#fff3d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"
E = json.load(open(f"{LR}/env_example.json")); A = json.load(open(f"{LR}/assoc_example.json")); D = pd.DataFrame(A["dets"])
stas = [s for s in ["PR01", "PR02", "PR03", "PR04", "PR05", "FMW", "LON", "LO2", "OBSR", "RCM", "RCS", "RER", "RVC"] if s in E["env"]]
t = np.arange(E["t0"], E["t0"] + len(next(iter(E["env"].values()))))
Z = np.array([[np.nan if v is None else v for v in E["env"][s]] for s in stas])
cm = LinearSegmentedColormap.from_list("e", ["#ffffff", "#ffe9b3", "#f0a33c", "#a34f0b"])

# ---------- C2: how v1 grouped the blast ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How v1 grouped one blast: a wrong label and an extra event", "Colour: how hard each station shook (× its own noise). ● = when each detection started, the time v1 grouped on.")
a = fig.add_axes([0.08, 0.2, 0.6, 0.6])
im = a.imshow(np.clip(Z, 0, 1.5), aspect="auto", cmap=cm, vmin=0, vmax=1.5, extent=(t[0], t[-1] + 1, len(stas) - 0.5, -0.5), interpolation="nearest")
for i, s in enumerate(stas):
    for r in D[(D.sta == s) & (D.ts >= t[0]) & (D.ts <= t[-1])].itertuples(): a.plot(r.ts, i, "o", ms=9, color=COL[r.cls], mec=INK, mew=0.8)
for x_, lab, col, ha, dx in ((-164, "v1 event 1: 'eq'", COL["eq"], "left", 3), (-44, "v1 event 2: 'su'", COL["su"], "left", 3)):
    a.axvline(x_, color=col, lw=2.5, ls=(0, (5, 3))); a.text(x_ + dx, -0.75, lab, color=col, fontsize=12.5, fontweight="bold", va="bottom", ha=ha)
a.set_yticks(range(len(stas)), stas, fontsize=11); a.set_xlabel("seconds from the PNSN origin"); a.grid(False); a.set_ylim(len(stas) - 0.5, -1.4)
cb = fig.add_axes([0.08, 0.095, 0.2, 0.018]); c = fig.colorbar(im, cax=cb, orientation="horizontal"); c.set_ticks([0, 0.5, 1, 1.5]); c.set_ticklabels(["1×", "3×", "10×", "30×"]); c.ax.tick_params(labelsize=10)
fig.text(0.29, 0.103, "shaking vs the station's own noise", fontsize=11, color=INK2, va="center")
tx = fig.add_axes([0.72, 0.18, 0.26, 0.64]); tx.axis("off")
tx.text(0, 1.0, "The ground shook once", fontsize=15, fontweight="bold", color=INK, va="top")
tx.text(0, 0.92, "from about +10 s, when the blast\nreached Rainier. Before that only\nshort spikes at RCM and RCS.", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
tx.text(0, 0.7, "Event 2: wrong members", fontsize=14, fontweight="bold", color=COL["su"], va="top")
tx.text(0, 0.63, "Several stations started an 'su'\ndetection 30–40 s before the shaking\n(the blast at the window's edge).\nThey started together with the 'px'\nones, so v1 put them in the same\nevent: votes su 5 · px 3 · eq 1.", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
tx.text(0, 0.24, "Event 1: an extra event", fontsize=14, fontweight="bold", color=COL["eq"], va="top")
tx.text(0, 0.17, "OBSR, RCM and RCS fired earlier,\non short spikes and background,\nnot on an event. A ghost event.", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
foot(fig, "PNSN blast uw61506017 (2018-11-30, ~90 km away). Envelopes: 1 s RMS, 1–20 Hz, over each station's noise (env_example.json).\n"
          "Detections: QuakeXNet re-run (assoc_example.json); v1 events MR0592357, MR0592358 from the v1 catalog.")
fig.savefig(f"{OUT}/2_v1_grouping.png"); plt.close(fig)

# ---------- C3: start vs peak at the stations ----------
sel = ["PR01", "PR02", "PR04", "PR05", "FMW", "LON", "RCM", "RCS"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Start times mix early and centred detections; peaks separate them", "Same blast, same detections, shown by when they started (left) and when they peaked (right)")
for j, (key, ttl, mk) in enumerate([("ts", "When each detection STARTED", "o"), ("tp", "When each detection PEAKED", "D")]):
    a = fig.add_axes([0.08 + j * 0.47, 0.32, 0.4, 0.48]); a.axvspan(15, 60, color=SHAKE, lw=0, zorder=0)
    for i, s in enumerate(sel):
        for r in D[(D.sta == s)].itertuples():
            x = getattr(r, key)
            if -120 <= x <= 120 and r.cls in ("su", "px") and -60 <= r.tp <= 100: a.plot(x, i, mk, ms=11, color=COL[r.cls], mec=INK, mew=0.8)
    a.set_yticks(range(len(sel)), sel, fontsize=11); a.invert_yaxis(); a.set_xlim(-80, 110); a.grid(axis="y", visible=False)
    a.set_title(ttl, loc="left", fontsize=14, color=INK, fontweight="bold"); a.set_xlabel("seconds from the PNSN origin", fontsize=12)
    a.text(37, len(sel) - 0.35, "blast at\nRainier", ha="center", va="bottom", fontsize=10.5, color="#b07a00")
    if key == "ts":
        a.axvspan(-35, 15, color="#e9eef7", alpha=0.8, lw=0, zorder=0); a.text(-10, -0.9, "one blob: su and px start together", ha="center", fontsize=12, color=INK, va="bottom")
    else:
        a.axvspan(-5, 25, color=GH, alpha=0.12, lw=0, zorder=0); a.axvspan(35, 65, color=COL["px"], alpha=0.15, lw=0, zorder=0)
        a.text(10, -0.9, "early 'su'", ha="center", fontsize=12, color=COL["su"], va="bottom", fontweight="bold"); a.text(50, -0.9, "centred 'px'", ha="center", fontsize=12, color=COL["px"], va="bottom", fontweight="bold")
        a.text(85, -0.9, "coda 'su'", ha="center", fontsize=12, color=COL["su"], va="bottom")
    a.set_ylim(len(sel) - 0.4, -1.3)
fig.text(0.08, 0.215, "Why the peak is the better clock", fontsize=15, fontweight="bold", color=INK)
fig.text(0.08, 0.18, "• A detection starts when the event first slides into the window's edge, a position the classifier never learned,\n   so that window often says 'su'.\n"
                     "• It peaks when the event sits where the classifier was trained to see it (onset 5–40 s in): the label there is the trustworthy one.\n"
                     "• Each event has one such moment, shared by all stations; grouping on it keeps the early and late windows out of the vote.",
         fontsize=12.5, color=INK2, va="top", linespacing=1.5)
foot(fig, "Only the su and px detections near the blast are shown (assoc_example.json). Yellow: blast shaking at Rainier.")
fig.savefig(f"{OUT}/3_start_vs_peak_example.png"); plt.close(fig)

# ---------- C4: across 3,190 PNSN events ----------
R = pd.read_csv(f"{SP}/start_peak_stats.csv"); g = R.groupby("cls")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Across 3,190 PNSN events, peaks line up and carry the right label", "The same re-run detections, looked at by start time and by peak time")
a = fig.add_axes([0.07, 0.22, 0.38, 0.55]); cl = ["eq", "px", "su"]; nm = {"eq": "earthquakes", "px": "blasts", "su": "surface events"}; x = np.arange(3)
st_ = [g.ts_iqr.median()[c] for c in cl]; pk_ = [g.tp_iqr.median()[c] for c in cl]
a.bar(x - 0.18, st_, 0.34, color=MUTED); a.bar(x + 0.18, pk_, 0.34, color=INK)
for i in range(3):
    a.text(i - 0.18, st_[i] + 0.8, f"{st_[i]:.0f} s", ha="center", fontsize=12.5); a.text(i + 0.18, pk_[i] + 0.8, f"{pk_[i]:.0f} s", ha="center", fontsize=12.5, fontweight="bold")
a.set_xticks(x, [nm[c] for c in cl]); a.set_ylabel("spread across stations (s, IQR)"); a.grid(axis="x", visible=False); a.set_ylim(0, 52)
a.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=MUTED), plt.Rectangle((0, 0), 1, 1, color=INK)], labels=["start times", "peak times"], frameon=False, fontsize=12, loc="upper left")
a.set_title("One event's peaks agree to ~10 s", loc="left", fontsize=14, color=INK, fontweight="bold")
b = fig.add_axes([0.56, 0.22, 0.4, 0.55])
rows = [("blasts → px", g.first_px.mean()["px"], g.near_px.mean()["px"], COL["px"]), ("quakes → eq", g.first_eq.mean()["eq"], g.near_eq.mean()["eq"], COL["eq"]), ("surface → su", g.first_su.mean()["su"], g.near_su.mean()["su"], COL["su"])]
for i, (lab, f_, n_, col) in enumerate(rows):
    b.plot([f_, n_], [i, i], color=AX, lw=3, zorder=1); b.plot(f_, i, "o", ms=13, color="#ffffff", mec=col, mew=2.5, zorder=2); b.plot(n_, i, "D", ms=12, color=col, mec=INK, mew=0.8, zorder=3)
    b.text(min(f_, n_) - 0.03, i, pc(min(f_, n_)), ha="right", va="center", fontsize=12.5); b.text(max(f_, n_) + 0.03, i, pc(max(f_, n_)), ha="left", va="center", fontsize=12.5, fontweight="bold")
b.set_yticks(range(3), [r[0] for r in rows]); b.invert_yaxis(); b.set_xlim(0.2, 1.05); b.xaxis.set_major_formatter(lambda v, _: pc(v)); b.grid(axis="y", visible=False); b.set_ylim(2.5, -0.6)
b.set_title("Right label: first detection ○ vs peak-aligned ◆", loc="left", fontsize=14, color=INK, fontweight="bold")
fig.text(0.07, 0.125, "Regrouping the same detections by peak instead of start (one vote per station, ≥ 3 stations) raises the macro F1\n"
         "against PNSN from 0.862 to 0.879 on 3,205 events. The cost: surface events lose a little (88% → 81%).", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
foot(fig, "Per event and station: the earliest-starting detection, and the one peaking nearest the event's median peak (detections peaking −30 to +150 s from\n"
          "the PNSN origin). Spread = interquartile range across stations. QuakeXNet re-run on PNSN events (data/label_rules/phase2_assoc_blind.py).")
fig.savefig(f"{OUT}/4_start_vs_peak_all.png"); plt.close(fig)

# ---------- C5: ghosts ----------
G = json.load(open(f"{LR}/phase3/ghost_summary.json"))["start W120"]; gl = G["ghost_label"]; tot = sum(gl.values())
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Ghost events: events in the catalog that never shook", "A group of ≥ 3 stations that fired together, with no shaking of its own")
a = fig.add_axes([0.05, 0.47, 0.42, 0.33]); a.set_xlim(-80, 80); a.set_ylim(0, 2.3); a.set_yticks([]); a.spines["left"].set_visible(False); a.grid(False)
x = np.linspace(-80, 80, 400); env = 0.2 + 0.05 * np.sin(x) + 1.6 * np.exp(-((x - 30) / 12) ** 2) * (x > 10)
a.plot(x, env, color=INK, lw=1.5); a.axhline(0.6, color="#c0471c", lw=1.2, ls=(0, (4, 3))); a.text(-78, 0.65, "3 × noise", fontsize=11, color="#c0471c")
a.axvspan(-40, 5, color=GH, alpha=0.15, lw=0); a.text(-17, 2.15, "ghost's time:\nquiet", ha="center", fontsize=12, color=GH, fontweight="bold", va="top")
a.axvspan(15, 60, color=COL["px"], alpha=0.15, lw=0); a.text(37, 2.15, "real event:\nshaking", ha="center", fontsize=12, color=COL["px"], fontweight="bold", va="top")
a.set_xlabel("time at one station (schematic)", fontsize=12); a.set_title("How to tell: the energy test", loc="left", fontsize=14, color=INK, fontweight="bold")
fig.text(0.05, 0.4, "A group is ghost-like if fewer than 3 of its stations reach\n3 × their noise in its own time window.", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
b = fig.add_axes([0.57, 0.47, 0.38, 0.33])
cls_ = ["eq", "su", "px"]; vals = [G["ghost_by_class"][c] for c in cls_]
b.bar(range(3), vals, 0.6, color=GH)
for i, v in enumerate(vals): b.text(i, v + 0.25, f"{v:.0f}", ha="center", fontsize=13, fontweight="bold")
b.set_xticks(range(3), ["before PNSN\nearthquakes", "before PNSN\nsurface events", "before PNSN\nblasts"], fontsize=11); b.set_ylabel("ghosts per 100 events", fontsize=12); b.set_ylim(0, 12.5); b.grid(axis="x", visible=False)
b.set_title(f"~{G['ghost_per100']:.0f} per 100 events, {pc(gl['su'] / tot)} labelled su", loc="left", fontsize=13.5, color=INK, fontweight="bold")
fig.text(0.05, 0.28, "Where ghosts come from", fontsize=15, fontweight="bold", color=INK)
fig.text(0.05, 0.235, "• Background detections that happen to fire together at 3 stations (v1 event 1 in the example: OBSR, RCM, RCS).\n"
                      "• Leftover windows of a real event, early or coda, that line up with each other instead of joining it.\n"
                      "   Early windows read 'su', so most ghosts are 'su'.\n"
                      "• They sit just before real events, so they inflate surface-event counts right around the events we care most about.",
         fontsize=12.5, color=INK2, va="top", linespacing=1.5)
foot(fig, f"Counts: v1-style start-time grouping on {G['n_events']:,} PNSN events; extra groups within 100 s before an event that fail the energy test (raw; ~6 per 100 after subtracting the\n"
          "ghost-like share of background groups). data/label_rules/ghost_count.py, phase3/ghost_summary.json.")
fig.savefig(f"{OUT}/5_ghosts.png"); plt.close(fig)
print("ok")
