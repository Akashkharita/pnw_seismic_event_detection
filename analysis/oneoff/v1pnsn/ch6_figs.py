import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
os.environ.setdefault("OMP_NUM_THREADS", "4")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
from pick_summit import STATIONS, SUMMIT
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch6_event_level"; EN = "/data/wsd01/ak287/event_net"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; V3, AMB, BAD, TINT = "#9a9993", "#eda100", "#d03b3b", "#f4f3ee"
NAME = {"eq": "earthquake", "px": "explosion", "su": "surface event"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="EVENT-LEVEL FEATURES"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def fair(path):
    r = {}
    for line in open(path):
        if line.startswith(("A", "B")) and not line.startswith(("A: ", "B: ")):
            k = line[:31].strip(); r[k] = [float(v) for v in line[31:].split()]
    return r
SETS = ["station\naverage", "QuakeXNet", "+ amp-\nlitude", "+ pickers", "+ time\nof day", "no Quake-\nXNet"]
F = {m: fair(p) for m, p in (("v13", f"{EN}/fair_v13.txt"), ("v6", f"{EN}/fair_v6.txt"), ("v3", "/data/wsd01/ak287/event_net_v3/fair_v3.txt"))}
km = lambda la, lo: np.hypot((la - SUMMIT[0]) * 111.2, (lo - SUMMIT[1]) * 111.2 * np.cos(np.radians(SUMMIT[0])))

# ---------- 1: example ----------
q = pd.read_csv(f"{EN}/qxn.csv"); EID = "su_pnsn3153003"
e = q[(q.id == EID) & (q.model == "v13")].copy()
e["la"] = [STATIONS[s][0] for s in e.station]; e["lo"] = [STATIONS[s][1] for s in e.station]
e["vote"] = e[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1); e["vote"] = e.vote.map({0: "eq", 1: "px", 2: "su"})
A = pd.read_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/ch6_A_pred.csv"); ex = A[A.id == EID].iloc[0]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "One station's vote is noisy; the event is seen by twenty", "A summit surface event, 3 Mar 2021 (PNSN analyst: su). Dots = stations, coloured by QuakeXNet's vote, sized by loudness")
a = fig.add_axes([0.04, 0.1, 0.44, 0.7]); a.set_aspect(1 / np.cos(np.radians(SUMMIT[0])))
for s, (la, lo, _) in STATIONS.items():
    if s not in set(e.station): a.plot(lo, la, "o", ms=5, mfc="none", mec=AX, mew=1)
sz = 60 + 900 * (np.log10(e.amp) - np.log10(e.amp).min()) / np.ptp(np.log10(e.amp))
a.scatter(e.lo, e.la, s=sz, c=[COL[v] for v in e.vote], edgecolor="white", lw=1.5, zorder=3)
a.plot(*SUMMIT[::-1], "^", ms=16, color=INK, zorder=4); a.text(SUMMIT[1] - 0.012, SUMMIT[0] - 0.022, "summit", fontsize=11.5, color=INK, fontweight="bold", ha="right")
x0_, y0_ = -122.02, 46.62; dl = 10 / (111.2 * np.cos(np.radians(SUMMIT[0]))); a.plot([x0_, x0_ + dl], [y0_, y0_], color=INK, lw=2.5); a.text(x0_ + dl / 2, y0_ + 0.01, "10 km", ha="center", fontsize=11, color=INK)
for s in e.sort_values("amp").station.tail(3): r = e[e.station == s].iloc[0]; a.text(r.lo + 0.014, r.la - 0.012, s.split(".")[1], fontsize=11, color=INK)
a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
for k, v in enumerate(["px", "su"]): a.scatter([], [], s=120, c=COL[v], label=f"votes {NAME[v]} ({(e.vote == v).sum()})")
a.legend(frameon=False, fontsize=12, loc="upper left", bbox_to_anchor=(0, 1.02)); a.text(0.0, 0.0, "", transform=a.transAxes)
r = fig.add_axes([0.52, 0.1, 0.46, 0.7]); r.axis("off"); r.set_xlim(0, 1); r.set_ylim(0, 1)
r.text(0, 0.98, "Averaging the stations", fontsize=15, fontweight="bold", color=INK, va="top")
r.text(0, 0.9, f"{(e.vote == 'px').sum()} of {len(e)} stations vote explosion → label: explosion  ✗", fontsize=13.5, color=BAD, fontweight="bold", va="top")
r.text(0, 0.76, "What the event-level classifier also sees", fontsize=15, fontweight="bold", color=INK, va="top")
top3 = e.sort_values("amp").tail(3); ratio = top3.amp.min() / e.amp.median()
rows = [("Where is it loudest?", f"RCM, OBSR, RCS: {ex.top_d_summit:.1f} km from the summit,\n{ratio:.0f}× louder than the median station. Blasts are\nloudest at the network edge, towards the quarries."),
        ("Do pickers see an earthquake?", f"Earthquake onset flagged at {int(ex.nE)} stations, an S wave at {int(ex.nS)}.\nPNSN earthquakes: ~6 stations each (median)."),
        ("What did QuakeXNet say?", f"Mean px {ex.q_px_mean:.2f}, su {ex.q_su_mean:.2f}: kept as input, not as the answer.")]
y = 0.67
for t, s in rows:
    r.text(0, y, t, fontsize=13, fontweight="bold", color=INK2, va="top"); r.text(0, y - 0.055, s, fontsize=12.5, color=INK2, va="top", linespacing=1.35); y -= 0.06 + 0.055 * (s.count("\n") + 1) + 0.02
r.text(0, 0.08, f"Event-level classifier → surface event (p = {ex.p_layer:.3f})  ✓", fontsize=14, color=COL["su"], fontweight="bold", va="top")
foot(fig, "Votes: QuakeXNet v13, most event-like window per station. Size ∝ log peak velocity (1–20 Hz). Open circles: no data. PNSN event 3153003 (test A).\nEarthquake onset flag: the a4 surface-event picker's earthquake class (≥ 0.5). S wave: PhaseNet S pick (≥ 0.5).")
fig.savefig(f"{OUT}/1_example.png"); plt.close(fig)

# ---------- 2: features ----------
from event_net import event_feats
f = event_feats(EN, "v13"); t = f[(f.split == "train") & (f.source == "pnsn")]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Three things a network sees that one station cannot", "Training events (PNSN analyst labels, 2010–20): 800 earthquakes, 219 explosions, 800 surface events")
specs = [("top_d_summit", "Where is it loudest?", "distance of the loudest stations\nfrom the summit (km)", np.arange(0, 21, 1)),
         ("nE", "Picker flags an earthquake onset", "stations where the surface-event\npicker says 'this is an earthquake'", np.arange(-0.5, 16.5, 1)),
         ("ps_share", "Clear P and S", "share of stations with both\nP and S picks", np.arange(0, 1.01, 0.05))]
for k, (c, ttl, xl, bins) in enumerate(specs):
    a = fig.add_axes([0.06 + k * 0.32, 0.3, 0.26, 0.45])
    for cl in ["eq", "px", "su"]:
        v = t[t.cls == cl][c].dropna().clip(bins[0], bins[-1]); h, _ = np.histogram(v, bins)
        a.step(bins[:-1], h / h.sum(), where="post", color=COL[cl], lw=2.4, label=f"{NAME[cl]} (median {v.median():.1f})" if c != "nE" else f"{NAME[cl]} (median {v.median():.0f})")
    a.set_title(ttl, loc="left", fontsize=14, fontweight="bold", color=INK); a.set_xlabel(xl, fontsize=11.5); a.yaxis.set_major_formatter(lambda q_, _: f"{100 * q_:.0f}%")
    a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.legend(frameon=False, fontsize=10.5, loc="upper right")
    if k == 0: a.set_ylabel("share of events")
fig.text(0.04, 0.165, "Surface events are loudest near the summit, explosions towards the network edge. Earthquakes get flagged by the picker and\n"
         "have the most stations with both P and S; explosions fewer, surface events almost none. QuakeXNet adds a fourth input.", fontsize=13, color=INK, va="top", linespacing=1.45)
foot(fig, "Picker = a4, a deep-learning picker trained on surface events, with an extra class that marks earthquake onsets so they are not taken for\nsurface events; flags counted at the 20 stations within 15 km. P and S picks: PhaseNet. Stations: all 30 UW/CC within 22 km. src/retrain/event_net.py.")
fig.savefig(f"{OUT}/2_features.png"); plt.close(fig)

# ---------- 3: data ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Training and testing the event-level classifier", "One row per event: features from every station within 22 km; a gradient-boosted tree classifier (fixed settings, no tuning)")
cards = [("Training", "events before 2021", "PNSN analyst events at Rainier stations:\n800 earthquakes, 219 explosions,\n800 surface events\n+ 800 picker-confirmed summit\nsurface events (from the retraining)\n\nClasses weighted equally.", TINT),
         ("Test A: analyst labels", "PNSN 2021–22, every event", "428 earthquakes, 72 explosions,\n248 surface events.\n\nLabels from PNSN analysts, not\nfrom our pickers or models.\n\nScore: macro F1.", "#e8f1fc"),
         ("Test B: the summit", "detections ≤5 km of the summit, 2021–22", "1,000 random v1 events + 300\nextra v1 'explosions'; PNSN\nearthquakes removed, no picker filter.\n\nNobody blasts there.\n\nScore: share called explosion\n(should be ~0).", "#e9f7f1")]
for k, (t1, t2, body, bg) in enumerate(cards):
    x0 = 0.04 + k * 0.315
    fig.patches.append(FancyBboxPatch((x0, 0.3), 0.29, 0.48, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=bg, lw=0))
    fig.text(x0 + 0.018, 0.75, t1, fontsize=16, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.018, 0.705, t2, fontsize=12, color=INK2, va="top")
    fig.text(x0 + 0.018, 0.64, body, fontsize=13, color=INK, va="top", linespacing=1.45)
foot(fig, "No validation set: the classifier's settings were fixed in advance (300 trees, learning rate 0.05), not tuned. Test A and B never overlap the training years.")
fig.savefig(f"{OUT}/3_data.png"); plt.close(fig)

# ---------- 4: ladder ----------
m = F["v13"]; fA = m["A_macro_f1"]; fB = m["B px"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Adding what the network sees, step by step", "QuakeXNet v13 underneath. Each bar adds one feature group to the one on its left; the last bar leaves QuakeXNet out")
cols = [V3, COL["su"], COL["su"], COL["su"], "#a9c8ee", "#c9c8c1"]
for k, (vals, ttl, fmt, lim) in enumerate(((fA, "Test A: macro F1 (higher is better)", lambda v: f"{v:.2f}", (0.8, 0.97)),
                                            (fB, "Test B: summit called explosion (lower is better)", lambda v: f"{100 * v:.1f}%", (0, 0.16)))):
    a = fig.add_axes([0.06 + k * 0.48, 0.25, 0.42, 0.5]); x = np.arange(6)
    a.bar(x, vals, 0.64, color=cols)
    for i, v in enumerate(vals): a.text(i, v + (lim[1] - lim[0]) * 0.015, fmt(v), ha="center", fontsize=12.5, fontweight="bold" if i == 3 else None)
    a.set_ylim(*lim); a.set_xticks(x, SETS, fontsize=10); a.set_title(ttl, loc="left", fontsize=13.5, fontweight="bold", color=INK)
    a.grid(axis="y", color=GRID); a.set_axisbelow(True)
    if k == 1: a.yaxis.set_major_formatter(lambda q_, _: f"{100 * q_:.0f}%")
    a.add_patch(Rectangle((2.6, lim[0]), 0.8, (lim[1] - lim[0]) * 0.995, fill=False, ec=INK, lw=1.6, ls=(0, (3, 2))))
fig.text(0.04, 0.13, f"Chosen: QuakeXNet + amplitude + pickers (dashed box): F1 {fA[0]:.2f} → {fA[3]:.2f}, summit explosions {100 * fB[0]:.0f}% → {100 * fB[3]:.1f}%. "
         "Time of day adds nothing,\nand without QuakeXNet at all the network features alone already reach "
         f"F1 {fA[5]:.2f} and {100 * fB[5]:.1f}%.", fontsize=13, color=INK, va="top", linespacing=1.45)
foot(fig, f"Test A n = 748 PNSN events 2021–22; test B n = 1,000 random summit detections. {EN}/fair_v13.txt (station QC applied).")
fig.savefig(f"{OUT}/4_ladder.png"); plt.close(fig)

# ---------- 5: confusion ----------
CL = ["eq", "px", "su"]; nA = {"eq": 428, "px": 72, "su": 248}
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Test A: from averaging stations to the event-level classifier", "PNSN analyst events 2021–22 (428 eq, 72 px, 248 su). Rows = analyst label; each row adds to 100%")
for k, (col_i, ttl, x0) in enumerate(((0, "average of stations (v13)", 0.1), (3, "event-level classifier (v13)", 0.43))):
    P = np.array([[m[f"A {r}->{c}"][col_i] for c in CL] for r in CL])
    a = fig.add_axes([x0, 0.16, 0.26, 0.58]); a.imshow(P, cmap="Blues", vmin=0, vmax=1.15)
    for i in range(3):
        for j in range(3):
            a.text(j, i - 0.07, f"{100 * P[i, j]:.0f}%", ha="center", va="center", fontsize=17 if i == j else 15, fontweight="bold" if i == j else None, color="white" if P[i, j] > 0.55 else INK)
            a.text(j, i + 0.25, f"{round(P[i, j] * nA[CL[i]])}", ha="center", va="center", fontsize=9.5, color="white" if P[i, j] > 0.55 else MUTED)
    a.set_xticks(range(3), ["earth-\nquake", "explo-\nsion", "surface"], fontsize=12); a.set_yticks(range(3), ["earthquake", "explosion", "surface"] if k == 0 else [""] * 3, fontsize=12)
    a.xaxis.tick_top(); a.tick_params(length=0); [s.set_visible(False) for s in a.spines.values()]; a.set_title(ttl, fontsize=15, fontweight="bold", color=INK, pad=40)
    if k == 0: a.add_patch(Rectangle((0.5, 1.5), 1, 1, fill=False, ec=BAD, lw=3))
t = fig.add_axes([0.74, 0.16, 0.24, 0.58]); t.axis("off")
rows = [("surface → explosion", m["A su->px"][0], m["A su->px"][3]), ("earthquakes right", m["A eq->eq"][0], m["A eq->eq"][3]), ("explosions right", m["A px->px"][0], m["A px->px"][3]),
        ("earthquake → surface", m["A eq->su"][0], m["A eq->su"][3])]
t.text(0, 1.0, "What changed", fontsize=15, fontweight="bold", color=INK, va="top")
for i, (lab, o, n) in enumerate(rows):
    y = 0.88 - i * 0.19; t.text(0, y, lab, fontsize=12.5, color=INK2, va="top"); t.text(0, y - 0.06, f"{100 * o:.0f}%  →  {100 * n:.0f}%", fontsize=21, fontweight="bold", color=INK, va="top")
t.text(0, 0.12, "Earthquakes called surface\nevents barely move: see the\nlimits slide.", fontsize=12, color=BAD, va="top", linespacing=1.4)
foot(fig, "Small numbers = events. Classifier = QuakeXNet + amplitude + pickers. /data/wsd01/ak287/event_net/fair_v13.txt.")
fig.savefig(f"{OUT}/5_confusion.png"); plt.close(fig)

# ---------- 6: old vs new ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Most of the gain comes from the event level, not the new model", "Same tests, same features, three QuakeXNet versions underneath: v3 (old), v6, v13 (new)")
for k, (key, ttl, fmt, lim) in enumerate((("A_macro_f1", "Test A: macro F1 (higher is better)", lambda v: f"{v:.2f}", (0.75, 0.98)),
                                          ("B px", "Test B: summit called explosion (lower is better)", lambda v: f"{100 * v:.1f}%", (0, 0.45)))):
    a = fig.add_axes([0.06 + k * 0.48, 0.27, 0.42, 0.43]); x = np.arange(3); w = 0.36
    b0 = [F[mm][key][0] for mm in ("v3", "v6", "v13")]; b1 = [F[mm][key][3] for mm in ("v3", "v6", "v13")]
    a.bar(x - w / 2, b0, w, color=V3, label="average of stations"); a.bar(x + w / 2, b1, w, color=COL["su"], label="event-level classifier")
    for xx, v in zip(list(x - w / 2) + list(x + w / 2), b0 + b1): a.text(xx, v + (lim[1] - lim[0]) * 0.015, fmt(v), ha="center", fontsize=12)
    nq = F["v13"][key][5]; a.axhline(nq, color=INK, lw=1.2, ls=(0, (4, 3)), label="network features only (no QuakeXNet)")
    a.set_xticks(x, ["v3 (old)", "v6", "v13 (new)"], fontsize=12.5); a.set_ylim(*lim); a.set_title(ttl, loc="left", fontsize=13.5, fontweight="bold", color=INK)
    a.grid(axis="y", color=GRID); a.set_axisbelow(True)
    if k == 1: a.yaxis.set_major_formatter(lambda q_, _: f"{100 * q_:.0f}%")
    if k == 1: fig.legend(*a.get_legend_handles_labels(), frameon=False, fontsize=12.5, loc="upper left", bbox_to_anchor=(0.04, 0.83), ncol=3)
fig.text(0.04, 0.17, f"With the event-level classifier on top, v3, v6 and v13 end within {100 * (max(F[mm]['A_macro_f1'][3] for mm in F) - min(F[mm]['A_macro_f1'][3] for mm in F)):.1f} F1 points"
         f" and {100 * (max(F[mm]['B px'][3] for mm in F) - min(F[mm]['B px'][3] for mm in F)):.1f} points of summit explosions;\nv13 is best, by a little. "
         "Averaged per event without the classifier, the old v3 even beats v13 on both tests.\n"
         "The retraining fixed the station-level labels; for the event label, the network features do most of the work.", fontsize=13, color=INK, va="top", linespacing=1.45)
foot(fig, "Classifier = QuakeXNet + amplitude + pickers; same station QC in all runs.\nThe retraining's summit gate counts single-station detections; here stations are averaged per event first.")
fig.savefig(f"{OUT}/6_old_vs_new.png"); plt.close(fig)

# ---------- 7: limits ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What the event-level classifier does not solve", "Three things to know before trusting the labels")
box = [("A first score that was too good", "The first test scored macro F1 0.957,\nbut its 'true' labels were chosen with\nthe same pickers and clock we fed in:\na pickers-only model scored 0.954.\n\nSo every number in this chapter\ncomes from labels we did not make:\nPNSN analysts (test A) and\nunfiltered summit detections (B)."),
       ("Weak events stay hard", f"Test A events with ≤3 stations\nabove 10 dB (n = 27): macro F1\n{m['A macro_f1 | n10 <=3 (n=27)'][3]:.2f}, against {m['A macro_f1 | n10 >=8 (n=687)'][3]:.2f} for well-recorded\nevents.\n\nThe weak earthquakes are mostly\nregional (median ~80 km away) and\nabout half are called surface events:\nthe local network sees them faintly."),
       ("Summit 'earthquakes'", f"{100 * m['B eq'][3]:.0f}% of summit detections are called\nearthquakes; none matches a USGS\nComCat earthquake, and most are\nweak (median 3 stations > 10 dB).\n\nLikely surface events, possibly\nsmall uncatalogued quakes.\nLeft open.")]
for k, (t1, body) in enumerate(box):
    x0 = 0.04 + k * 0.315
    fig.patches.append(FancyBboxPatch((x0, 0.3), 0.29, 0.49, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=TINT, lw=0))
    fig.text(x0 + 0.018, 0.76, t1, fontsize=15, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.018, 0.68, body, fontsize=13.5, color=INK2, va="top", linespacing=1.5)
foot(fig, "Time of day was left out of the classifier: it adds nothing (F1 0.946 → 0.943) and the clock is kept as an independent check on explosions. weak_eq_v13.txt, summit_eq_su.txt.")
fig.savefig(f"{OUT}/7_limits.png"); plt.close(fig)
print("ok")
