import json, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/v1_association"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834", "no": "#c3c2b7"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.955, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.895, s, fontsize=14, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"

# ---------- 1: time offset ----------
F = json.load(open("fig_data.json"))
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "v1's event time comes ~40 s before the shaking", "QuakeXNet scans each station in 100 s windows every 10 s; v1 kept the start of the first window that fired")
a = fig.add_axes([0.05, 0.56, 0.9, 0.26]); a.axis("off"); a.set_xlim(-130, 70); a.set_ylim(-0.5, 7.5)
for k in range(9):
    s0 = -90 + k * 10; y = 6.6 - k * 0.72; fired = s0 <= -5 and s0 >= -90
    a.add_patch(plt.Rectangle((s0, y), 100, 0.5, fc="#cde2fb" if fired else "#f3f2ee", ec=COL["su"] if fired else AX, lw=1))
    if k == 0: a.text(s0 - 2, y + 0.25, "first window that fires →", ha="right", va="center", fontsize=12, color=INK)
a.plot([-90, -90], [-0.3, 7.3], color=INK, lw=2); a.text(-90, -0.45, "v1 event time", ha="center", va="top", fontsize=12.5, color=INK, fontweight="bold")
a.plot([0, 0], [-0.3, 7.3], color="#eda100", lw=2.5); a.text(0, -0.45, "shaking starts", ha="center", va="top", fontsize=12.5, color="#b07a00", fontweight="bold")
a.annotate("", xy=(-90, 7.35), xytext=(0, 7.35), arrowprops=dict(arrowstyle="<->", color=INK2, lw=1.5)); a.text(-45, 7.45, "up to ~90 s", ha="center", va="bottom", fontsize=12, color=INK2)
b = fig.add_axes([0.1, 0.13, 0.47, 0.33])
for key, lab, col in (("dt_eq_near", "PNSN earthquakes ≤ 20 km", COL["eq"]), ("dt_su", "PNSN surface events", COL["su"])):
    h = F[key]; e = np.array(h["edges"]); v = np.array(h["per_event"]); c = e[:-1] + 5; bg = v[np.abs(c) >= 200].mean()
    m = (c >= -150) & (c <= 50); b.plot(c[m], (v - bg)[m], color=col, lw=2.2, marker="o", ms=4, label=lab)
b.axhline(0, color=AX, lw=1); b.axvspan(-110, 0, color="#f3f2ee", lw=0, zorder=0)
b.set_xlabel("v1 event time minus PNSN arrival (s)"); b.set_ylabel("v1 events per 10 s\nabove chance", fontsize=12); b.legend(frameon=False, fontsize=12, loc="upper left")
b.set_title("Against PNSN: v1 times sit 10–100 s early, most often ~45 s", loc="left", fontsize=13.5, color=INK)
t = fig.add_axes([0.63, 0.13, 0.34, 0.33]); t.axis("off")
t.text(0, 1.0, "Two more checks, same answer", fontsize=14.5, fontweight="bold", color=INK, va="top")
t.text(0, 0.86, "median 40 s   QuakeXNet peak time − v1 time\nmedian 39 s   STA/LTA onset − v1 time\n(spread about 7 – 69 s)", fontsize=13, color=INK2, va="top", family="DejaVu Sans Mono", linespacing=1.5)
t.text(0, 0.4, "So anything measured at the v1 time\nmeasures the quiet before the event:\nthe AmpLoc v1 window, early features.", fontsize=13, color=INK, va="top", linespacing=1.4)
foot(fig, "Top: schematic. Bottom: v1 events around PNSN arrivals, minus the chance level (v1 events far from any PNSN event).\n"
          "Checks: QuakeXNet peak time and the STA/LTA onset detector (src/su_features.py), measured 2026-09-19.")
fig.savefig(f"{OUT}/1_time_offset.png"); plt.close(fig)

# ---------- 2: blast example ----------
X = json.load(open(f"{R0}/data/label_rules/assoc_example.json"))
D = pd.DataFrame(X["dets"]); stas = ["PR01", "PR02", "PR03", "PR04", "PR05", "FMW", "LON", "LO2", "OBSR", "RCM", "RCS", "RER", "RVC"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "One blast, two v1 events, and the main one labelled 'surface event'", "PNSN blast uw61506017 (2018-11-30, ~90 km away): each station's detections, start ● → peak ◆, coloured by class")
a = fig.add_axes([0.1, 0.14, 0.6, 0.68])
a.axvspan(15, 60, color="#fff3d6", lw=0, zorder=0); a.text(37, len(stas) - 0.35, "blast shaking\nat Rainier", ha="center", va="top", fontsize=11.5, color="#b07a00")
for i, st in enumerate(stas):
    for r in D[D.sta == st].itertuples():
        if r.ts < -260 or r.ts > 200: continue
        a.plot([r.ts, r.tp], [i, i], color=COL[r.cls], lw=3, solid_capstyle="round", alpha=0.9)
        a.plot(r.ts, i, "o", color=COL[r.cls], ms=8); a.plot(r.tp, i, "D", color=COL[r.cls], ms=7, mec="#ffffff", mew=1)
for t_, lab, cl in ((-164, "v1 event 1: 'eq'\n(3 stations)", COL["eq"]), (-44, "v1 event 2: 'su'\nvotes su 5 · px 3 · eq 1", COL["su"])):
    a.axvline(t_, color=cl, lw=2, ls=(0, (5, 3))); a.text(t_ + 3, -1.25, lab, fontsize=11.5, color=cl, va="top", fontweight="bold")
a.set_yticks(range(len(stas)), stas, fontsize=11.5); a.set_ylim(-2.6, len(stas) - 0.2); a.invert_yaxis(); a.set_xlim(-260, 200)
a.set_xlabel("seconds from the PNSN origin time"); a.grid(axis="y", visible=False)
t = fig.add_axes([0.74, 0.14, 0.24, 0.68]); t.axis("off")
t.text(0, 1.0, "What happened", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, "• Several stations fire twice: an\n  early 'su' window (the blast sits in\n  its right half) and a later 'px' one\n  centred on the blast.\n\n"
                "• v1 grouped by start time, so the\n  early su windows dominate the vote:\n  the blast became 'su'.\n\n"
                "• Background detections at RCM, RCS\n  and OBSR minutes earlier became a\n  separate 'eq' event.", fontsize=12.5, color=INK2, va="top", linespacing=1.35)
for k, (lab, c) in enumerate([("su", COL["su"]), ("px", COL["px"]), ("eq", COL["eq"])]):
    t.add_patch(plt.Rectangle((0.02 + k * 0.3, 0.02), 0.06, 0.035, color=c, transform=t.transAxes)); t.text(0.1 + k * 0.3, 0.037, lab, fontsize=12, va="center", color=INK)
foot(fig, "Detections from the per-station QuakeXNet runs (data/label_rules/assoc_example.json); v1 events from data/master_catalog.parquet (MR0592357, MR0592358).\n"
          "Arrival at Rainier ≈ 15 s after the origin for a source ~90 km away.")
fig.savefig(f"{OUT}/2_blast_example.png"); plt.close(fig)

# ---------- 3: why + how often ----------
S = json.load(open(f"{R0}/data/label_rules/shift_test.json")); G = json.load(open(f"{R0}/data/label_rules/phase3/ghost_summary.json"))["start W120"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Why the early windows say 'su', and how often v1 makes extra events", "Left: 200 PNSN blasts shifted inside the 100 s window. Right: extra v1-style events just before PNSN events.")
a = fig.add_axes([0.07, 0.17, 0.5, 0.6])
bins = S["bins"]; tab = S["table"]["px"]; keep = [0, 1, 2, 3, 5]
labs = {0: "80–100 s\n(edge)", 1: "60–79 s", 2: "41–59 s", 3: "5–40 s\n(trained)", 5: "coda only\n(onset before)"}
xs = np.arange(len(keep)); bottom = np.zeros(len(keep))
for cls in ["px", "su", "eq", "no"]:
    v = np.array([tab[i][cls] for i in keep]); a.bar(xs, v, 0.65, bottom=bottom, color=COL[cls], label={"no": "no event"}.get(cls, cls))
    for x_, b_, vv in zip(xs, bottom, v):
        if vv >= 0.08: a.text(x_, b_ + vv / 2, pc(vv), ha="center", va="center", fontsize=11.5, color="#ffffff" if cls != "no" else INK)
    bottom += v
a.set_xticks(xs, [labs[i] for i in keep], fontsize=11.5); a.set_xlabel("where the blast's onset sits in the window (s from window start)"); a.yaxis.set_major_formatter(lambda v, _: pc(v))
a.set_ylim(0, 1); a.grid(axis="x", visible=False); a.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.1), fontsize=12)
b = fig.add_axes([0.66, 0.17, 0.31, 0.6]); gl = G["ghost_label"]; tot = sum(gl.values())
cls_ = ["eq", "su", "px"]; vals = [G["ghost_by_class"][c] for c in cls_]
b.bar(range(3), vals, 0.6, color=[COL[c] for c in cls_])
for i, v in enumerate(vals): b.text(i, v + 0.2, f"{v:.0f}", ha="center", fontsize=13, color=INK, fontweight="bold")
b.set_xticks(range(3), ["next to\nPNSN eq", "next to\nPNSN su", "next to\nPNSN px"], fontsize=11.5); b.set_ylabel("ghost-like extra events per 100"); b.grid(axis="x", visible=False); b.set_ylim(0, 12.5)
b.set_title(f"{G['ghost_per100']:.0f} per 100 PNSN events,\n{pc(gl['su'] / tot)} of them labelled su", loc="left", fontsize=13.5, color=INK)
foot(fig, "Left: shift test (src/review/shift_test); QuakeXNet was trained with the onset 5–40 s into the window, so a blast late in the window or in coda reads as su.\n"
          f"Right: v1-style start-time association on {G['n_events']:,} PNSN events; ghost-like = extra group ≤ 100 s before with < 3 stations above 3× noise (raw; ~6 corrected).")
fig.savefig(f"{OUT}/3_why_and_how_often.png"); plt.close(fig)

# ---------- 4: v1 summary ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What the v1 catalog taught us", "Three problems, each measured, each with a cause we can fix")
cols = [("Location", "#2a78d6", [("16%", "of su located (3–4 stations, strict filters)"), ("9.8 km", "ENVELOC vs AmpLoc for one event"), ("11 km", "AmpLoc v1 miss: its window fitted noise")]),
        ("Explosions", "#1baf7a", [("~6%", "of v1 px behave like blasts"), ("23% → 3%", "summit px share follows the network"), ("+12%", "fake rise in summit su from px errors")]),
        ("Association", "#eb6834", [("~40 s", "v1 time before the shaking"), ("su", "early windows vote on the event"), ("~6–8", "ghost events per 100 real ones")])]
for j, (name, col, items) in enumerate(cols):
    x0 = 0.05 + j * 0.31
    fig.patches.append(plt.Rectangle((x0, 0.13), 0.28, 0.68, transform=fig.transFigure, fc="#f7f7f4", ec=AX, lw=1))
    fig.patches.append(plt.Rectangle((x0, 0.77), 0.28, 0.04, transform=fig.transFigure, fc=col, ec="none"))
    fig.text(x0 + 0.015, 0.79, name, fontsize=16, fontweight="bold", color="#ffffff", va="center")
    for k, (big, txt) in enumerate(items):
        y = 0.68 - k * 0.19
        fig.text(x0 + 0.015, y, big, fontsize=28, fontweight="bold", color=col, va="center"); fig.text(x0 + 0.015, y - 0.065, txt, fontsize=12.5, color=INK2, va="center")
fig.text(0.05, 0.065, "Next: fixing each one.", fontsize=15, color=INK, fontweight="bold")
foot(fig, "All numbers measured on the v1 catalog (data/master_catalog.parquet and its ENVELOC / AmpLoc locations) in the previous chapters.")
fig.savefig(f"{OUT}/4_v1_summary.png"); plt.close(fig)
print("ok")
