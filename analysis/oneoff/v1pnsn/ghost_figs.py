import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/v1_ghosts"; LR = f"{R0}/data/label_rules"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834", "no": "#c3c2b7"}; GH = "#8a5cc7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")

# ---------- 1: what association does ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Association: turning station detections into events", "Each station only says 'something happened here, it looked like X'. Association decides which of those belong together.")
steps = [("1 · Each station detects", 0.04), ("2 · Group by time (≥ 3 stations)", 0.36), ("3 · Vote the label", 0.68)]
DET = [("STA1", 10, "px"), ("STA2", 14, "px"), ("STA3", 12, "su"), ("STA4", 18, "px"), ("STA5", 60, "su")]
for k, (ttl, x0) in enumerate(steps):
    a = fig.add_axes([x0, 0.47, 0.28, 0.33]); a.set_xlim(-10, 80); a.set_ylim(-0.7, 4.7); a.invert_yaxis(); a.grid(False)
    a.set_yticks(range(5), [d[0] for d in DET], fontsize=11); a.set_xticks([]); a.spines["bottom"].set_visible(False)
    a.set_title(ttl, loc="left", fontsize=13, color=INK, fontweight="bold")
    if k >= 1: a.axvspan(4, 26, color="#e9eef7", lw=0, zorder=0)
    for i, (s_, t_, c_) in enumerate(DET):
        inside = 4 <= t_ <= 26
        a.plot(t_, i, "D", ms=12, color=COL[c_], alpha=1 if (k == 0 or inside) else 0.3, mec=INK if (k >= 1 and inside) else "none")
    if k == 2:
        a.text(78, 4.4, "→ px (3 of 4)", ha="right", fontsize=14, color=COL["px"], fontweight="bold")
fig.text(0.04, 0.38, "Two ways this goes wrong", fontsize=16, fontweight="bold", color=INK)
fig.text(0.04, 0.33, "A · Wrong members", fontsize=14, color=INK, fontweight="bold"); fig.text(0.04, 0.29, "Detections that are not about the event's own\nmoment (an early window, background chatter) get into the\ngroup and swing the vote: the blast is called 'su'.", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
fig.text(0.52, 0.33, "B · Extra events (ghosts)", fontsize=14, color=GH, fontweight="bold"); fig.text(0.52, 0.29, "Leftover detections of the same event, or of\nnothing, line up with each other and form their own\n≥ 3-station group: a second event that never shook.", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
foot(fig, "Diamonds = one station's detection, at the time it peaked, coloured by the class QuakeXNet gave it. Shaded = the time group. Schematic.")
fig.savefig(f"{OUT}/1_association.png"); plt.close(fig)

# ---------- 2: ground shook once ----------
E = json.load(open(f"{LR}/env_example.json")); A = json.load(open(f"{LR}/assoc_example.json")); M = json.load(open(f"{LR}/merge_example.json"))
stas = ["PR01", "PR02", "PR03", "PR04", "PR05", "FMW", "LON", "LO2", "OBSR", "RCM", "RCS", "RER", "RVC"]; stas = [s for s in stas if s in E["env"]]
t = np.arange(E["t0"], E["t0"] + len(next(iter(E["env"].values()))))
Z = np.array([[np.nan if v is None else v for v in E["env"][s]] for s in stas])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The ground shook once; the catalog got two events", "PNSN blast uw61506017: how strongly each station shook (colour, × its own noise) and when its detections peaked (◆)")
a = fig.add_axes([0.08, 0.2, 0.62, 0.6])
cm = LinearSegmentedColormap.from_list("e", ["#ffffff", "#ffe9b3", "#f0a33c", "#a34f0b"])
im = a.imshow(np.clip(Z, 0, 1.5), aspect="auto", cmap=cm, vmin=0, vmax=1.5, extent=(t[0], t[-1] + 1, len(stas) - 0.5, -0.5), interpolation="nearest")
D = pd.DataFrame(A["dets"])
for i, s in enumerate(stas):
    for r in D[(D.sta == s) & (D.tp >= t[0]) & (D.tp <= t[-1])].itertuples(): a.plot(r.tp, i, "D", ms=9, color=COL[r.cls], mec=INK, mew=0.8)
g1, g2 = M["groups"]["1"], M["groups"]["2"]
for g, col, lab, ha, dx in ((g1, GH, "group 1 · 'su' · ghost", "right", -3), (g2, COL["px"], "group 2 · 'px' · the blast", "left", 3)):
    a.axvline(g["med"], color=col, lw=2.5, ls=(0, (5, 3))); a.text(g["med"] + dx, -0.75, lab, color=col, fontsize=12.5, fontweight="bold", va="bottom", ha=ha)
a.set_yticks(range(len(stas)), stas, fontsize=11); a.set_xlabel("seconds from the PNSN origin"); a.grid(False); a.set_ylim(len(stas) - 0.5, -1.4)
cb = fig.add_axes([0.08, 0.095, 0.2, 0.018]); c = fig.colorbar(im, cax=cb, orientation="horizontal"); c.set_ticks([0, 0.5, 1, 1.5]); c.set_ticklabels(["1×", "3×", "10×", "30×"]); c.ax.tick_params(labelsize=10)
fig.text(0.29, 0.103, "shaking vs the station's own noise", fontsize=11, color=INK2, va="center")
tx = fig.add_axes([0.74, 0.17, 0.24, 0.62]); tx.axis("off")
tx.text(0, 1.0, "What the colours say", fontsize=15, fontweight="bold", color=INK, va="top")
tx.text(0, 0.9, "Shaking only from about +10 s,\nwhen the blast reaches Rainier.\nBefore that: quiet, apart from\nshort spikes at RCM and RCS.", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
tx.text(0, 0.6, "What association made", fontsize=15, fontweight="bold", color=INK, va="top")
tx.text(0, 0.5, "Group 1 at 0 s: 8 stations, mostly\n'su' votes, while the ground was still\nquiet. A ghost.\n\nGroup 2 at +45 s: 8 stations,\n'px'. The real blast.\n\nv1 (start-time grouping) also made\ntwo events: an 'eq' at −164 s and\nthe blast itself, labelled 'su'.", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
foot(fig, "Envelopes: 1 s RMS of 1–20 Hz vertical, over each station's median noise 150–400 s before (data/label_rules/env_example.json). Groups: peak-time association of the\n"
          "same detections (merge_example.json). v1 events: MR0592357 and MR0592358.")
fig.savefig(f"{OUT}/2_shook_once.png"); plt.close(fig)

# ---------- 3: why ghosts form ----------
mem = {"su": [(v["sta"], v["tp"]) for v in g1["votes"] if v["cls"] == "su"], "px": [(v["sta"], v["tp"]) for v in g2["votes"] if v["cls"] == "px"]}
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Why the ghost forms: the early windows line up too", "The blast reaches all stations at nearly the same time, so the early 'su' detections also peak together")
for j, (cls, ttl, gc, gname) in enumerate([("su", "P(su) at the ghost group's stations", GH, "ghost group"), ("px", "P(px) at the real group's stations", COL["px"], "real group")]):
    a = fig.add_axes([0.07 + j * 0.47, 0.27, 0.42, 0.46]); a.axvspan(10, 60, color="#fff3d6", lw=0, zorder=0)
    sts = [m[0] for m in mem[cls]]; tps = [m[1] for m in mem[cls]]
    for r in A["recs"]:
        if r["sta"] not in sts: continue
        tt = np.array(r["t"]); p = np.array(r[cls]); m = (tt >= -100) & (tt <= 150); a.plot(tt[m], p[m], color=COL[cls], lw=1.8, alpha=0.85)
    lo, hi = min(tps), max(tps); a.axvspan(lo - 2, hi + 2, color=gc, alpha=0.18, lw=0)
    for st_, tp_ in mem[cls]:
        r = [x for x in A["recs"] if x["sta"] == st_][0]; k = int(np.argmin(np.abs(np.array(r["t"]) - tp_))); a.plot(tp_, r[cls][k], "D", ms=9, color=COL[cls], mec=INK, mew=1)
    a.text((lo + hi) / 2, 1.03, f"{gname}: {len(tps)} stations peak within {hi - lo:.0f} s", ha="center", fontsize=12.5, color=gc, fontweight="bold")
    a.set_xlim(-100, 150); a.set_ylim(0, 1.1); a.set_title(ttl + "\n" + ", ".join(sts), loc="left", fontsize=12.5, color=INK, pad=24); a.set_xlabel("window centre, s from the PNSN origin")
    a.text(35, 0.03, "blast at Rainier", ha="center", fontsize=11, color="#b07a00")
fig.text(0.04, 0.15, "Each station's early 'su' detection is a real response to the blast, seen too early in the window (the 5–40 s problem). Because the stations\n"
         "see the blast together, these early detections peak together, pass the '≥ 3 stations at the same time' test and become an event of their own,\n"
         "about 40 s before the real one. Two background 'eq' detections at RCM and RCS (short spikes) joined the ghost group as well.", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
foot(fig, "QuakeXNet sliding-window probabilities, smoothed as in detection (assoc_example.json); ◆ = the detection's peak used for grouping. Groups from merge_example.json.")
fig.savefig(f"{OUT}/3_why_ghosts.png"); plt.close(fig)

# ---------- 4: how we spot them, how many ----------
G = json.load(open(f"{LR}/phase3/ghost_summary.json")); st_ = G["start W120"]; pk = G.get("peak W60", {})
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How we spot ghosts, and how many there are", "A real event shakes its own stations; a ghost's stations are still quiet when it happens")
a = fig.add_axes([0.05, 0.47, 0.42, 0.33]); a.set_xlim(-80, 80); a.set_ylim(0, 2.2); a.set_yticks([]); a.spines["left"].set_visible(False); a.grid(False)
x = np.linspace(-80, 80, 400); env = 0.2 + 0.05 * np.sin(x) + 1.6 * np.exp(-((x - 30) / 12) ** 2) * (x > 10)
a.plot(x, env, color=INK, lw=1.5); a.axhline(0.6, color="#c0471c", lw=1.2, ls=(0, (4, 3))); a.text(-78, 0.65, "3 × noise", fontsize=11, color="#c0471c")
a.axvspan(-40, 5, color=GH, alpha=0.15, lw=0); a.text(-17, 2.0, "ghost's time:\nquiet", ha="center", fontsize=12, color=GH, fontweight="bold", va="top")
a.axvspan(15, 60, color=COL["px"], alpha=0.15, lw=0); a.text(37, 2.0, "real event:\nshaking", ha="center", fontsize=12, color=COL["px"], fontweight="bold", va="top")
a.set_xlabel("time at one station (schematic)", fontsize=12); a.set_title("The energy test", loc="left", fontsize=14, color=INK, fontweight="bold")
fig.text(0.05, 0.4, "A group just before a real event is ghost-like if fewer than 3 of its\nstations reach 3 × their noise before the real event's onset.", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
b = fig.add_axes([0.58, 0.47, 0.38, 0.33]); gl = st_["ghost_label"]; tot = sum(gl.values())
vals = [(f"v1 style\n(start time)", 5.9, 8.1), ("peak time\n(before merge)", 8.2, None)]
b.bar([0], [8.1], 0.5, color=GH, alpha=0.35); b.bar([0], [5.9], 0.5, color=GH); b.bar([1], [8.2], 0.5, color=GH)
b.text(0, 8.4, "8 raw · ~6 corrected", ha="center", fontsize=11.5, color=INK); b.text(1, 8.5, "~8 corrected", ha="center", fontsize=11.5, color=INK)
b.set_xticks([0, 1], [v[0] for v in vals], fontsize=11.5); b.set_ylabel("ghosts per 100 PNSN events", fontsize=12); b.set_ylim(0, 10.5); b.grid(axis="x", visible=False)
b.set_title(f"{100 * gl['su'] / tot:.0f}% of ghosts are labelled su", loc="left", fontsize=14, color=INK, fontweight="bold")
fig.text(0.05, 0.27, "What this does to the catalog", fontsize=15, fontweight="bold", color=INK)
fig.text(0.05, 0.225, "• Roughly 6–8 fake events per 100 real ones, placed just before them, and most called 'surface event'.\n"
                      "• They sit next to the events PNSN cares about most, and blasts attract the most (peak grouping: ~13 per 100 blasts).\n"
                      "• v2 merges a quiet group into the next one (shared stations, energy test): on held-out events ghosts fall 10.4 → 1.1 per 100,\n"
                      "   95% of real early groups kept. Not perfect: this blast's ghost survives, because RCM and RCS had real spikes before it.",
         fontsize=12.5, color=INK2, va="top", linespacing=1.5)
foot(fig, f"{st_['n_events']:,} PNSN events (Phase 2 set). Corrected = minus the ghost-like share of background groups far from any event. data/label_rules/ghost_count.py, merge_energy.py.")
fig.savefig(f"{OUT}/4_spot_and_count.png"); plt.close(fig)
print("ok", list(G.keys()))
