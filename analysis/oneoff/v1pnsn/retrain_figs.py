import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch5_new_model"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; V3, V4, V13, BAD = "#9a9993", "#eda100", "#0b0b0b", "#d03b3b"; TRAIN = "#fff3d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"
ev = {}
for line in open(f"{R0}/models/quakexnet_v4/eval.log"):
    if line.startswith(("v3 {", "new {")): k, j = line.split(" ", 1); ev[k] = json.loads(j)

# ---------- 1: why retrain ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Retraining step 1: show the classifier events anywhere in the window", "v4: same architecture and training events, but the onset placed anywhere from the window's start to past its end")
a = fig.add_axes([0.07, 0.2, 0.55, 0.56]); a.axvspan(5, 40, color=TRAIN, lw=0, zorder=0); a.text(22.5, 0.77, "old training\npositions", ha="center", fontsize=11.5, color="#b07a00", va="top")
for k, col, lab in (("v3", V3, "old model (v3)"), ("new", V4, "retrained (v4)")):
    d = ev[k]["px_called_su_by_pos"]; x = np.array([int(z) for z in d]); y = np.array(list(d.values())); o = np.argsort(x)
    a.plot(x[o], y[o], color=col, lw=2.8, marker="o", ms=5, label=lab)
a.set_xlim(95, -35); a.set_ylim(0, 0.8); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.set_ylabel("blasts called 'surface event'"); a.set_xlabel("onset position in the window (s); right = coda only")
a.legend(frameon=False, fontsize=13, loc="upper left"); a.set_title("Blasts called su, by where the onset sits", loc="left", fontsize=14, color=INK, fontweight="bold")
t = fig.add_axes([0.67, 0.2, 0.31, 0.56]); t.axis("off")
t.text(0, 1.0, "Macro F1 on the test split", fontsize=15, fontweight="bold", color=INK, va="top")
rows = [("inside 5–40 s", ev["v3"]["training_range"]["macro_f1"], ev["new"]["training_range"]["macro_f1"]), ("outside 5–40 s", ev["v3"]["outside"]["macro_f1"], ev["new"]["outside"]["macro_f1"]),
        ("all positions", ev["v3"]["all"]["macro_f1"], ev["new"]["all"]["macro_f1"])]
for i, (lab, o, n) in enumerate(rows):
    y = 0.84 - i * 0.2; t.text(0, y, lab, fontsize=13.5, color=INK2, va="top"); t.text(0, y - 0.07, f"{o:.2f}  →  {n:.2f}", fontsize=24, fontweight="bold", color=INK if i else MUTED, va="top")
t.text(0, 0.18, "The position problem is solved.\nBlasts stay px wherever they sit.", fontsize=13.5, color=COL["px"], fontweight="bold", va="top", linespacing=1.4)
foot(fig, "Test split of the training catalog (PNWML, 151,762 windows at shifted positions). v3 = the model behind the v1 catalog. models/quakexnet_v4/eval.log.")
fig.savefig(f"{OUT}/1_why_retrain.png"); plt.close(fig)

# ---------- 2: v4 broke the summit ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "But v4 broke the summit: it called its surface events 'explosions'", "The summit gate: nobody blasts on the summit, so a new model must not raise the share of summit detections called px")
a = fig.add_axes([0.07, 0.2, 0.5, 0.56]); st = ["OBSR", "PR04", "RCM", "STAR"]; o = [0.10, 0.22, 0.35, 0.12]; n = [0.68, 0.88, 0.54, 0.28]; x = np.arange(4); w = 0.36
a.bar(x - w / 2, o, w, color=V3, label="old model (v3)"); a.bar(x + w / 2, n, w, color=BAD, label="retrained (v4)")
for xx, v in zip(x - w / 2, o): a.text(xx, v + 0.015, pc(v), ha="center", fontsize=12.5)
for xx, v in zip(x + w / 2, n): a.text(xx, v + 0.015, pc(v), ha="center", fontsize=12.5, fontweight="bold")
a.set_xticks(x, st); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.set_ylim(0, 1); a.set_ylabel("summit detections called px"); a.grid(axis="x", visible=False)
a.legend(frameon=False, fontsize=12.5, loc="upper right"); a.set_title("Summit stations, continuous data 2010–21", loc="left", fontsize=14, color=INK, fontweight="bold")
t = fig.add_axes([0.63, 0.2, 0.35, 0.56]); t.axis("off")
t.text(0, 1.0, "Why we missed it", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "We only watched blasts called su.\nThe test split did show surface\nevents called px rising (8% → 20%),\nbut nobody read that cell.\n\nAt the summit the damage was in\nweak events: at OBSR in 2019–20\n95% of detections below SNR 2\nbecame px (v3: 4%).", fontsize=13, color=INK2, va="top", linespacing=1.45)
t.text(0, 0.28, "New rule: every candidate model must\npass the summit gate before it is\nrun on the catalog.", fontsize=13.5, color=INK, fontweight="bold", va="top", linespacing=1.4)
foot(fig, "v4's full re-run was stopped at 65,500 of 102,086 station-days once the summit check failed. Share = px / (px + su) per station, 2010–21.")
fig.savefig(f"{OUT}/2_v4_summit.png"); plt.close(fig)

# ---------- 3: the search ----------
G = {"v3": (0.26, 9062), "v5": (0.53, 3998), "v6": (0.34, 4676), "v7": (0.52, 2438), "v8": (0.52, 3064), "v9": (0.41, 4492), "v10": (0.35, 5789), "v11": (0.48, 4618), "v12": (0.58, 1719), "v13": (0.12, 6969)}
what = {"v3": "old model", "v5": "bury in noise", "v6": "velocity input", "v7": "balance stations", "v8": "Rainier noise", "v9": "+ site augmentation",
        "v10": "cleaned noise", "v11": "cleaned training noise", "v12": "3 augmentations", "v13": "+ summit surface events"}
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Recap: eight versions, none beat the old model", "Summit gate: detections called px on the same 96 summit station-days (lower is right; beat the old model)")
a = fig.add_axes([0.07, 0.3, 0.62, 0.46]); ks = list(G); x = np.arange(len(ks))
cols = [V3 if k == "v3" else (COL["px"] if G[k][0] < 0.26 else (BAD if G[k][0] >= 0.45 else V4)) for k in ks]
a.bar(x, [G[k][0] for k in ks], 0.62, color=cols)
for i, k in enumerate(ks): a.text(i, G[k][0] + 0.012, pc(G[k][0]), ha="center", fontsize=12, fontweight="bold" if k in ("v3", "v13") else None)
a.axhline(0.26, color=V3, lw=1.5, ls=(0, (4, 3))); a.text(len(ks) - 0.5, 0.275, "old model", ha="right", fontsize=11, color=INK2)
a.set_xticks(x, [f"{k} · {what[k]}" for k in ks], fontsize=11, rotation=35, ha="right"); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.set_ylim(0, 0.65); a.grid(axis="x", visible=False)
a.set_ylabel("summit detections called px")
t = fig.add_axes([0.73, 0.24, 0.25, 0.52]); t.axis("off")
t.text(0, 1.0, "What we learned", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "• Noise, units, station balance\n  and augmentation did not fix it.\n\n• v6 (velocity + noise burial) was\n  the best of them, still worse\n  than the old model.\n\n• So the cause had to be in what\n  the classes were taught to be.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "All runs 28–30 Oct 2026 on the same data except where noted; gate = 96 summit station-days (OBSR, PR04, RCM, RCS, STAR in 2014, 2016, 2019), px/(px+su).\n"
          "v4 is not in the gate (its full run was stopped); src/retrain/gate_compare.py.")
fig.savefig(f"{OUT}/3_search.png"); plt.close(fig)

# ---------- 4: root cause ----------
tr = pd.read_csv("/data/wsd01/ak287/px_diag/train_feats.csv"); cu = pd.read_csv("/data/wsd01/ak287/summit_su/curated_feats.csv")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Training surface events were long; the summit's are short", "Signal duration on the vertical component")
a = fig.add_axes([0.07, 0.2, 0.55, 0.56]); bins = np.arange(0, 61, 2)
for d, col, lab in ((tr[tr.cls == "su"].duration_s, COL["su"], "training surface events"), (tr[tr.cls == "px"].duration_s, COL["px"], "training explosions"),
                    (cu.duration_s, INK, "summit surface events")):
    h, _ = np.histogram(d.clip(upper=60), bins); a.step(bins[:-1], h / h.sum(), where="post", color=col, lw=2.6 if col == INK else 2.2, label=f"{lab} (median {d.median():.0f} s)")
a.axvspan(0, 8, color="#f3f2ee", lw=0, zorder=0); a.text(4, a.get_ylim()[1] * 0.97, "< 8 s", ha="center", va="top", fontsize=11.5, color=INK2)
a.set_xlabel("signal duration (s)"); a.set_ylabel("share of traces per 2 s"); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.legend(frameon=False, fontsize=12, loc="upper right"); a.set_xlim(0, 60)
t = fig.add_axes([0.67, 0.2, 0.31, 0.56]); t.axis("off")
t.text(0, 1.0, "What the model learned", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, f"Only {pc((tr[tr.cls == 'su'].duration_s < 8).mean())} of training su are shorter\nthan 8 s; {pc((cu.duration_s < 8).mean())} of summit su are.\n\nTraining su were mostly long rockfalls\nand flows; short non-earthquake\nsignals were mostly blasts.\nSo: 'short and not a quake = px'.", fontsize=13, color=INK2, va="top", linespacing=1.45)
t.text(0, 0.3, "A simple classifier on physical\nfeatures, trained on the same data,\nmakes the same mistake: the training\nset, not the network, is the problem.", fontsize=13, color=INK, va="top", linespacing=1.4)
foot(fig, "Training: PNWML traces the classifier learned from (velocity, 50 Hz). Summit: 15,319 curated summit surface-event traces (next slide).\n"
          "src/retrain/px_diag.py, summit_su.py")
fig.savefig(f"{OUT}/4_root_cause.png"); plt.close(fig)

# ---------- 5: curated set + v13 ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "v13: add real summit surface events, and the summit gate passes", "3,098 summit events confirmed as surface events by phase pickers (no S wave, not quake-like), added to the training su")
a = fig.add_axes([0.07, 0.2, 0.42, 0.52]); st = ["ALL", "OBSR", "RCM", "RCS", "STAR"]
gate = {"v3": [0.26, 0.08, 0.34, 0.45, 0.05], "v6": [0.34, 0.38, 0.32, 0.29, 0.41], "v13": [0.12, 0.14, 0.13, 0.08, 0.09]}
x = np.arange(len(st)); w = 0.26
for k, (m, col) in enumerate((("v3", V3), ("v6", V4), ("v13", V13))):
    a.bar(x + (k - 1) * w, gate[m], w * 0.92, color=col, label={"v3": "old (v3)", "v6": "best before (v6)", "v13": "v13"}[m])
for i, v in enumerate(gate["v13"]): a.text(i + w, v + 0.012, pc(v), ha="center", fontsize=11.5, fontweight="bold")
a.set_xticks(x, st); a.yaxis.set_major_formatter(lambda v, _: pc(v)); a.set_ylim(0, 0.55); a.grid(axis="x", visible=False); a.legend(frameon=False, fontsize=12, loc="upper right")
a.set_title("Summit gate: detections called px", loc="left", fontsize=14, color=INK, fontweight="bold")
t = fig.add_axes([0.55, 0.2, 0.43, 0.52]); t.axis("off")
t.text(0, 1.0, "And it still works elsewhere", fontsize=15, fontweight="bold", color=INK, va="top")
rows = [("Test split, onsets anywhere (F1)", "0.57", "0.77", "0.78"), ("Rainier benchmark 2021–22 (F1)", "0.73", "0.66", "0.79"),
        ("  su called px there", "21%", "34%", "12%"), ("Summit su in the gate", "9,062", "4,676", "6,969")]
t.text(0.66, 0.88, "v3", fontsize=12.5, color=INK2, ha="center"); t.text(0.8, 0.88, "v6", fontsize=12.5, color=INK2, ha="center"); t.text(0.94, 0.88, "v13", fontsize=12.5, color=INK, ha="center", fontweight="bold")
for i, (lab, a3, a6, a13) in enumerate(rows):
    y = 0.78 - i * 0.13; t.text(0, y, lab, fontsize=12.5, color=INK, va="center")
    t.text(0.66, y, a3, fontsize=13, color=INK2, ha="center", va="center"); t.text(0.8, y, a6, fontsize=13, color=INK2, ha="center", va="center"); t.text(0.94, y, a13, fontsize=14, color=INK, ha="center", va="center", fontweight="bold")
t.text(0, 0.2, "Cost: weak blasts (8–12 dB) called su rise 6% → 11%.\nNext problem: one station's vote is still noisy, so the\nlabel has to come from all stations together.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Curated set: v3 events ≤ 5 km from the summit 2010–22, kept if pickers find no quake-like S and ≥ 3 stations are clear; 2021–22 held out.\n"
          "Benchmark: 2021–22 Rainier events labelled by evidence other than the classifier (/data/wsd01/ak287/bench). Trained 30 Oct 2026.")
fig.savefig(f"{OUT}/5_v13.png"); plt.close(fig)
print("ok")
