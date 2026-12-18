import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch4_assoc_fix"; LR = f"{R0}/data/label_rules"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; GH = "#8a5cc7"; OLD, NEW = "#9a9993", "#0b0b0b"; SHAKE = "#fff3d6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"

# ---------- 1: three changes ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Fixing the association: three changes, same classifier", "The station detections and their labels are untouched; only how they are grouped and counted changes")
cards = [("1 · Group by peak time", COL["px"],
          "Put each detection at its peak:\nthe moment the event sat where\nthe classifier was trained to\nsee it.\n\nPeaks within 60 s form a group.\nEach station votes once, with\nits strongest detection.",
          "was: by start time, 120 s"),
         ("2 · Weight votes by SNR", "#eda100",
          "A station that barely rises\nabove its own noise votes less.\n\nSNR = loudest 5 s around the\npeak ÷ the quiet 200 s before\nthe detection started.\nNo PNSN time is needed.",
          "was: every vote equal"),
         ("3 · Merge quiet groups", GH,
          "Merge a group into the next one\nwhen they share a station, are\n≤ 90 s apart, and fewer than 3\nof its stations shook above\n3 × noise before the next\ngroup's onset (energy test).\nThis removes ghosts.",
          "was: every ≥ 3-station group is an event")]
for j, (ttl, col, body, was) in enumerate(cards):
    x0 = 0.04 + j * 0.32
    fig.patches.append(plt.Rectangle((x0, 0.2), 0.3, 0.6, transform=fig.transFigure, fc="#f7f7f4", ec=AX, lw=1))
    fig.patches.append(plt.Rectangle((x0, 0.74), 0.3, 0.06, transform=fig.transFigure, fc=col, ec="none"))
    fig.text(x0 + 0.012, 0.77, ttl, fontsize=15, fontweight="bold", color="#ffffff", va="center")
    fig.text(x0 + 0.015, 0.7, body, fontsize=14, color=INK, va="top", linespacing=1.5)
    fig.text(x0 + 0.015, 0.235, was, fontsize=12.5, color=MUTED, va="bottom", style="italic")
fig.text(0.04, 0.12, "Everything is chosen without the PNSN origin: windows and thresholds were picked on 2010–17 events and tested on 2018–22.", fontsize=13, color=INK2)
foot(fig, "QuakeXNet re-run on 3,205 PNSN events (data/label_rules: phase2_assoc_blind.py, phase3_analyze.py, merge_energy.py).")
fig.savefig(f"{OUT}/1_three_changes.png"); plt.close(fig)

# ---------- 2: event time ----------
T = json.load(open("v2_timing.json"))
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The event time now sits on the shaking", "Catalog event times against PNSN arrivals, chance level removed: v1 (start of the first window) vs grouping by peak")
for j, (key, ttl) in enumerate([("eq_near", "PNSN earthquakes ≤ 20 km"), ("su", "PNSN surface events")]):
    a = fig.add_axes([0.07 + j * 0.47, 0.27, 0.41, 0.5]); c = np.array(T[f"{key}_v1"]["c"]); m = (c >= -150) & (c <= 120)
    for name, col, lab in (("v1", OLD, "v1: start of first window"), ("v2_catalog", NEW, "grouped by peak")):
        ex = np.array(T[f"{key}_{name}"]["ex"]); a.plot(c[m], ex[m], color=col, lw=2.4, label=lab)
    a.axvline(0, color="#b07a00", lw=1.5, ls=(0, (4, 3))); a.text(2, a.get_ylim()[1] * 0.95, "PNSN arrival", fontsize=11.5, color="#b07a00", va="top")
    a.set_xlabel("catalog time minus PNSN arrival (s)", fontsize=12.5); a.set_title(f"{ttl} ({T[f'{key}_v1']['n']:,})", loc="left", fontsize=13.5, color=INK, fontweight="bold")
    if j == 0: a.set_ylabel("catalog events per PNSN event, per 5 s"); a.legend(frameon=False, fontsize=12, loc="upper left")
fig.text(0.07, 0.165, "v1 times sit ~48 s before the arrival and spread over 100 s: only ~35% fall within ±15 s of the most common offset.\n"
         "Peak times sit a constant ~25 s after the arrival (the window centre) and ~80% fall within ±15 s,\nso the onset is simply the catalog time − 25 s.",
         fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "All catalog events within 300 s of each PNSN event, minus the background rate far from it. v2 times: catalog_v2 association time (data/final/catalog.parquet t_catalog).")
fig.savefig(f"{OUT}/2_event_time.png"); plt.close(fig)

# ---------- 3: labels before/after ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Labels before and after, on the same detections", "Macro F1 against PNSN analyst labels, held-out 2018–22 events (origin-blind)")
a = fig.add_axes([0.07, 0.2, 0.5, 0.56])
steps = [("v1 grouping\n(start time)", 0.862, OLD), ("+ peak time", 0.879, "#6f6e69"), ("+ SNR weight", 0.893, "#3a3936"), ("+ ghost merge", 0.899, NEW)]
for i, (lab, v, col) in enumerate(steps):
    a.bar(i, v, 0.6, color=col); a.text(i, v + 0.002, f"{v:.3f}", ha="center", fontsize=14, fontweight="bold")
a.set_xticks(range(4), [s[0] for s in steps], fontsize=12); a.set_ylim(0.84, 0.91); a.set_ylabel("macro F1"); a.grid(axis="x", visible=False)
a.annotate("", xy=(3, 0.904), xytext=(0, 0.867), arrowprops=dict(arrowstyle="->", color=COL["px"], lw=2))
a.text(1.5, 0.9065, "+0.037  (95% CI of the peak + SNR gain: +0.017 to +0.045)", ha="center", fontsize=11.5, color=COL["px"])
t = fig.add_axes([0.63, 0.2, 0.35, 0.56]); t.axis("off")
t.text(0, 1.0, "What changed most", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.88, "Blasts called 'surface event'", fontsize=13.5, color=INK, va="top"); t.text(0, 0.8, "26%  →  17%", fontsize=26, fontweight="bold", color=COL["px"], va="top")
t.text(0, 0.6, "Events the classifier never saw", fontsize=13.5, color=INK, va="top"); t.text(0, 0.52, "0.827  →  0.852", fontsize=26, fontweight="bold", color=NEW, va="top")
t.text(0, 0.36, "Most of the gain comes from the peak\nkey; the ghost merge adds little to F1\n(its job is fewer fake events, next slide).", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
foot(fig, "3,205 PNSN events (eq 1,200, su 1,200, px 805): windows chosen on 2010–17, scores on 2018–22. Merge step from merge_energy.py (test dF1 +0.001 to +0.012).\n"
          "In the full catalog run the merge's F1 change was within noise (0.892 → 0.894).")
fig.savefig(f"{OUT}/3_labels.png"); plt.close(fig)

# ---------- 4: ghosts before/after ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Ghosts before and after: most fake events go, real ones stay", "Groups in the 100 s before a PNSN event, sorted by the energy test")
a = fig.add_axes([0.07, 0.2, 0.42, 0.56]); x = np.arange(2); w = 0.36
a.bar(x - w / 2, [10.4, 8.7], w, color=OLD, label="before merge"); a.bar(x + w / 2, [1.1, 8.3], w, color=NEW, label="after merge")
for xx, v in zip(x - w / 2, [10.4, 8.7]): a.text(xx, v + 0.2, f"{v}", ha="center", fontsize=13)
for xx, v in zip(x + w / 2, [1.1, 8.3]): a.text(xx, v + 0.2, f"{v}", ha="center", fontsize=13, fontweight="bold")
a.set_xticks(x, ["ghost-like groups\n(quiet)", "real early groups\n(shaking: foreshocks, su)"], fontsize=12); a.set_ylabel("per 100 PNSN events"); a.set_ylim(0, 12.5)
a.grid(axis="x", visible=False); a.legend(frameon=False, fontsize=12, loc="upper right")
a.set_title("Ghosts −89%, real early groups kept 95%", loc="left", fontsize=13.5, color=INK, fontweight="bold")
t = fig.add_axes([0.56, 0.2, 0.42, 0.56]); t.axis("off")
t.text(0, 1.0, "Checked on the whole catalog", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.88, "Extra events near PNSN events", fontsize=13.5, color=INK, va="top"); t.text(0, 0.8, "0.63 → 0.57 per event", fontsize=22, fontweight="bold", color=NEW, va="top")
t.text(0, 0.68, "at random times (control): 1.09 → 1.07, so the\nmerge acts where ghosts are, not everywhere.", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
t.text(0, 0.46, "Close pairs of real PNSN events", fontsize=13.5, color=INK, va="top"); t.text(0, 0.38, "1 of 321 merged by mistake", fontsize=22, fontweight="bold", color=NEW, va="top")
t.text(0, 0.24, "Not every ghost goes: when a station had a real\nspike before the event, the energy test calls the\ngroup 'shaking' and keeps it (next slide).", fontsize=12.5, color=INK2, va="top", linespacing=1.4)
foot(fig, "Left: held-out 2018–22 PNSN events, rule chosen on 2010–17 (merge_energy.py: share ≥ 1 station, ≤ 90 s apart, < 3 stations above 3 × noise).\n"
          "Right: full 1.55-million-event run, catalog_v2 with and without the merge.")
fig.savefig(f"{OUT}/4_ghosts.png"); plt.close(fig)

# ---------- 5: example after ----------
E = json.load(open(f"{LR}/env_example.json")); M = json.load(open(f"{LR}/merge_example.json")); A = json.load(open(f"{LR}/assoc_example.json"))
stas = [s for s in ["PR01", "PR02", "PR03", "PR04", "PR05", "FMW", "LON", "LO2", "OBSR", "RCM", "RCS", "RER", "RVC"] if s in E["env"]]
tt = np.arange(E["t0"], E["t0"] + len(next(iter(E["env"].values())))); Z = np.array([[np.nan if v is None else v for v in E["env"][s]] for s in stas])
cm = LinearSegmentedColormap.from_list("e", ["#ffffff", "#ffe9b3", "#f0a33c", "#a34f0b"])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The blast after the fix: right label, one ghost left", "Same blast and detections as before; ◆ = each station's vote in the two peak-time groups")
a = fig.add_axes([0.08, 0.2, 0.6, 0.6])
a.imshow(np.clip(Z, 0, 1.5), aspect="auto", cmap=cm, vmin=0, vmax=1.5, extent=(tt[0], tt[-1] + 1, len(stas) - 0.5, -0.5), interpolation="nearest")
for gk, col, lab, ha, dx in (("1", GH, "group 1 · 'su' · ghost", "right", -3), ("2", COL["px"], "group 2 · 'px' · the blast ✓", "left", 3)):
    g = M["groups"][gk]; a.axvline(g["med"], color=col, lw=2.5, ls=(0, (5, 3))); a.text(g["med"] + dx, -0.75, lab, color=col, fontsize=12.5, fontweight="bold", va="bottom", ha=ha)
    for v in g["votes"]:
        if v["sta"] in stas: a.plot(v["tp"], stas.index(v["sta"]), "D", ms=10, color=COL[v["cls"]], mec=INK, mew=0.9)
a.set_yticks(range(len(stas)), stas, fontsize=11); a.set_xlabel("seconds from the PNSN origin"); a.grid(False); a.set_ylim(len(stas) - 0.5, -1.4); a.set_xlim(-150, 200)
t = fig.add_axes([0.72, 0.18, 0.26, 0.64]); t.axis("off")
t.text(0, 1.0, "Fixed", fontsize=15, fontweight="bold", color=COL["px"], va="top")
t.text(0, 0.93, "The blast is its own group, voted\n'px' (px 4.4 · su 1.5). Under v1\nit was 'su' (su 3.1 · px 2.4).", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
t.text(0, 0.68, "Not fixed", fontsize=15, fontweight="bold", color=GH, va="top")
t.text(0, 0.61, "The early 'su' windows still line up\ninto group 1. The merge keeps it:\nRCM, RCS and LO2 rose above 3 ×\nnoise before the blast (short spikes),\nso the energy test reads 'shaking'.", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
t.text(0, 0.22, "This ghost is one of the ~1 in 10\nthat survive. The deeper cause is\nthe classifier's early 'su' windows.", fontsize=12.5, color=INK, va="top", linespacing=1.35)
foot(fig, "PNSN blast uw61506017. Envelopes (env_example.json), groups and energy test (merge_example.json): peak-time association, one vote per station.")
fig.savefig(f"{OUT}/5_example_after.png"); plt.close(fig)
print("ok")
