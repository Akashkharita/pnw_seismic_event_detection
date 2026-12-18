import json, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/v1_association"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834", "no": "#d6d5cf"}; TRAIN = "#fff3d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"
ARR = 15.0   # blast arrival at Rainier, s after origin (~90 km)

# ---------- A: one blast, all stations ----------
X = json.load(open(f"{R0}/data/label_rules/assoc_example.json"))
recs = [r for r in X["recs"] if max(r["px"]) > 0.2 or max(r["su"]) > 0.2]
order = ["PR01", "PR02", "PR03", "PR04", "PR05", "FMW", "LON", "LO2", "OBSR", "RCM", "RCS", "RER", "RVC"]
recs = sorted(recs, key=lambda r: order.index(r["sta"]) if r["sta"] in order else 99)
NPX = 0
for r in recs:
    pos = ARR - (np.array(r["t"]) - 50); k = int(np.argmax(r["px"]))
    if max(r["px"]) > 0.5 and 5 <= pos[k] <= 40: NPX += 1
print("stations px>0.5 in band:", NPX)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Each station calls the blast 'px' only inside the training window", f"PNSN blast uw61506017 (~90 km): probability vs where the onset sits in the window. {NPX} of 13 stations say px (> 0.5), all with the onset at 5–40 s.")
n = len(recs); ncol = 5; nrow = int(np.ceil(n / ncol))
for k, r in enumerate(recs):
    i, j = divmod(k, ncol); a = fig.add_axes([0.05 + j * 0.19, 0.6 - i * 0.24, 0.16, 0.19])
    pos = (ARR - (np.array(r["t"]) - 50)); m = (pos >= -60) & (pos <= 100)
    a.axvspan(5, 40, color=TRAIN, lw=0, zorder=0)
    a.plot(pos[m], np.array(r["su"])[m], color=COL["su"], lw=2); a.plot(pos[m], np.array(r["px"])[m], color=COL["px"], lw=2); a.plot(pos[m], np.array(r["eq"])[m], color=COL["eq"], lw=1.3)
    a.set_xlim(100, -60); a.set_ylim(0, 1); a.set_yticks([0, 0.5, 1]); a.tick_params(labelsize=10)
    a.set_title(r["sta"], loc="left", fontsize=12.5, color=INK, fontweight="bold", pad=3)
    if i == nrow - 1 or k >= n - ncol: a.set_xlabel("onset position (s)", fontsize=10.5)
    if j > 0: a.set_yticklabels([])
la = fig.add_axes([0.05 + (n % ncol) * 0.19, 0.6 - (nrow - 1) * 0.24, 0.16 * (ncol - n % ncol) + 0.03 * (ncol - n % ncol - 1), 0.19]); la.axis("off")
la.text(0, 0.95, "P(px)", color=COL["px"], fontsize=13, fontweight="bold", va="top"); la.text(0.35, 0.95, "P(su)", color=COL["su"], fontsize=13, fontweight="bold", va="top"); la.text(0.7, 0.95, "P(eq)", color=COL["eq"], fontsize=13, fontweight="bold", va="top")
la.add_patch(plt.Rectangle((0, 0.45), 0.08, 0.2, color=TRAIN, transform=la.transAxes)); la.text(0.11, 0.55, "onset 5–40 s: how QuakeXNet was trained", fontsize=12, va="center", color=INK2)
la.text(0, 0.15, "x-axis runs right to left: early windows (onset late,\nnear the right edge) on the left, coda-only on the right.", fontsize=11, va="center", color=MUTED)
foot(fig, "Onset position = blast arrival (~15 s after the origin, taken the same at all stations) minus the window start. The other stations (weak signal or background su)\n"
          "stay below 0.5 for px at every position. Probabilities: QuakeXNet sliding windows, smoothed as in detection (data/label_rules/assoc_example.json).")
fig.savefig(f"{OUT}/2d_blast_all_stations_position.png"); plt.close(fig)

# ---------- B: shift test, three classes ----------
z = np.load(f"{R0}/src/review/shift_test/shift_probs.npz", allow_pickle=True); P, off, cls, sta = z["P"], z["offsets"], z["cls"], z["sta"]
ORD = ["eq", "px", "no", "su"]; am = P.argmax(-1)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Outside the trained window, blasts turn 'su' and quakes fade to 'none'", "Shift test: 200 PNSN events per class, each slid through the 100 s window in 1 s steps; share labelled each class")
names = {"px": "PNSN blasts (px)", "eq": "PNSN earthquakes (eq)", "su": "PNSN surface events (su)"}
for j, c in enumerate(["px", "eq", "su"]):
    a = fig.add_axes([0.06 + j * 0.315, 0.2, 0.27, 0.58]); sel = cls == c
    shares = np.array([[(am[sel][:, t] == ORD.index(k)).mean() for t in range(len(off))] for k in ["px", "eq", "su", "no"]])
    a.stackplot(off, shares, colors=[COL["px"], COL["eq"], COL["su"], COL["no"]], lw=0)
    a.axvline(5, color=INK, lw=1.2, ls=(0, (4, 3))); a.axvline(40, color=INK, lw=1.2, ls=(0, (4, 3)))
    a.text(22.5, 1.02, "trained", ha="center", va="bottom", fontsize=11.5, color=INK)
    a.set_xlim(100, -60); a.set_ylim(0, 1); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.set_xticks([100, 60, 40, 5, -20, -60])
    a.set_xlabel("onset position in the window (s)", fontsize=12); a.set_title(f"{names[c]}\n{sel.sum()} events, {len(set(sta[sel]))} stations", loc="left", fontsize=13, color=INK, pad=18)
    if j: a.set_yticklabels([])
    mi = (off >= 5) & (off <= 40); late = (off >= 41) & (off <= 79); coda = (off <= -1) & (off >= -40)
    def sh(mask, k): return (am[sel][:, mask] == ORD.index(k)).mean()
    a.text(0.98, 0.03, f"right label: {pc(sh(mi, c))} inside → {pc(sh(late, c))} early win. → {pc(sh(coda, c))} coda", transform=a.transAxes, ha="right", fontsize=10.5, color=INK,
           bbox=dict(fc="#ffffff", ec="none", alpha=0.85))
lg = fig.add_axes([0.06, 0.06, 0.9, 0.05]); lg.axis("off")
for k, (lab, c) in enumerate([("px", COL["px"]), ("eq", COL["eq"]), ("su", COL["su"]), ("no event", COL["no"])]):
    lg.add_patch(plt.Rectangle((k * 0.14, 0.2), 0.025, 0.6, color=c, transform=lg.transAxes)); lg.text(k * 0.14 + 0.032, 0.5, lab, va="center", fontsize=12.5, color=INK, transform=lg.transAxes)
lg.text(0.58, 0.5, "x-axis: early windows (late onset) left, coda-only right", va="center", fontsize=12, color=MUTED, transform=lg.transAxes)
foot(fig, "Traces from the classifier's own training set (PNWML, SNR > 5 dB, UW/CC): even events it has seen fail outside the trained positions.\n"
          "Surface events are called px most often inside the window (17%), and ≤ 5% elsewhere. src/review/shift_test/shift_test.py")
fig.savefig(f"{OUT}/2e_shift_test_all_classes.png"); plt.close(fig)
print("ok")

# ---------- C: summary ----------
mi = (off >= 5) & (off <= 40); late = (off >= 41) & (off <= 79); coda = (off <= -1) & (off >= -40)
def shares(c, mask): return {k: (am[cls == c][:, mask] == ORD.index(k)).mean() for k in ORD}
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "QuakeXNet's labels are only right where it was trained to look", "It saw every training event with the onset 5–40 s into the window, and nowhere else")
hdr = ["onset 5–40 s\n(trained)", "onset 41–79 s\n(early window)", "coda only\n(late window)"]
for j, h_ in enumerate(hdr): fig.text(0.38 + j * 0.2, 0.79, h_, ha="center", va="center", fontsize=13.5, color=INK, fontweight="bold")
nm = {"no": "none"}
for i, (name, c) in enumerate([("PNSN blasts", "px"), ("PNSN earthquakes", "eq"), ("PNSN surface events", "su")]):
    y = 0.65 - i * 0.145
    fig.text(0.05, y, name, fontsize=15, color=COL[c], fontweight="bold", va="center")
    for j, mask in enumerate([mi, late, coda]):
        sh_ = shares(c, mask); right = sh_[c]; rest = sorted([(v, k) for k, v in sh_.items() if k != c], reverse=True)[:2]
        fig.patches.append(plt.Rectangle((0.3 + j * 0.2, y - 0.055), 0.16, 0.11, transform=fig.transFigure, fc=COL[c], alpha=0.25 + 0.7 * right, ec="none"))
        fig.text(0.38 + j * 0.2, y + 0.015, f"{pc(right)} {c}", ha="center", va="center", fontsize=16, color=INK, fontweight="bold")
        fig.text(0.38 + j * 0.2, y - 0.03, "rest: " + ", ".join(f"{pc(v)} {nm.get(k, k)}" for v, k in rest), ha="center", va="center", fontsize=10.5, color=INK)
fig.text(0.05, 0.255, "Why it matters", fontsize=15, fontweight="bold", color=INK)
fig.text(0.05, 0.225, "• Scanning every 10 s, only ~4 of the ~13 windows that see a 40 s event have its onset at 5–40 s; the rest are early or coda windows.\n"
                     "• Out of position, blasts leak into su and quakes drop to 'none'; surface events are rarely called px out of position (≤ 5%; 17% inside).\n"
                     "• v1 grouped detections by when they started, which is exactly when these early windows fire (next slides).",
         fontsize=12.5, color=INK2, va="top", linespacing=1.5)
foot(fig, "Shift test, 200 events per class from the training set (PNWML); share of window positions given each label. Early window: onset 41–79 s into the window;\n"
          "coda only: onset 1–40 s before the window starts. 'none' = QuakeXNet's no-event class.")
fig.savefig(f"{OUT}/2f_model_problem_summary.png"); plt.close(fig)
print("summary ok")
