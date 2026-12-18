"""Slide figures for the book chapter 'Source features', step 1 (path + site model): dashboard/book/figures/ch16_source/.

Same content as the PowerPoint dashboard/slides/path_site/path_site_step1.pptx, drawn as 1920x1080 PNG slides in the
book's style (as the other chapters' figure scripts). Data: dashboard/cluster_explainer/data/pathsite.json (built by
dashboard/cluster_explainer/build_pathsite.py from src/source/path_site.py outputs in /data/wsd01/ak287/source).
    ~/miniconda3/envs/surface/bin/python dashboard/book/src/source_figs.py
"""
import os, json, textwrap
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Circle

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "figures", "ch16_source")
D = json.load(open(os.path.join(HERE, "..", "..", "cluster_explainer", "data", "pathsite.json")))
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
BLUE, AMB, BAD, TINT, GOOD, GRAY, SRC = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a", "#b9b8b0", "#d48a00"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
BANDS = ["1-2", "2-4", "4-8", "8-16"]; BN = {"1-2": "1–2 Hz", "2-4": "2–4 Hz", "4-8": "4–8 Hz", "8-16": "8–16 Hz"}
SRCS = "Data: src/source/path_site.py -> /data/wsd01/ak287/source; figure data dashboard/cluster_explainer/data/pathsite.json."


def head(fig, t, s, eb="SOURCE FEATURES · CLEANING THE SOUND"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, textwrap.fill(s, 112), fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, textwrap.fill(t, 170), fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def new(): return plt.figure(figsize=(12.8, 7.2), dpi=150)
def save(fig, name): fig.savefig(os.path.join(OUT, name)); plt.close(fig); print("wrote", name)
def card(fig, x, y, w, h, title, lines, col=INK):
    box(fig, x, y, w, h, TINT)
    fig.text(x + 0.018, y + h - 0.035, title, fontsize=12.5, color=MUTED, va="top")
    for i, (t, c, bold) in enumerate(lines):
        fig.text(x + 0.018, y + h - 0.1 - i * 0.065, t, fontsize=14, color=c, va="top", fontweight="bold" if bold else "normal")
def divbars(a, items, lim, labels):
    y = np.arange(len(items)); v = np.array([x[1] for x in items])
    a.barh(y, v, 0.62, color=[BLUE if x >= 0 else SRC for x in v])
    for yy, vv in zip(y, v): a.text(vv + (0.012 if vv >= 0 else -0.012), yy, f"{vv:+.2f}", va="center", ha="left" if vv >= 0 else "right", fontsize=11, color=INK2)
    a.set_yticks(y, [x[0] for x in items]); a.axvline(0, color=INK, lw=1); a.set_xlim(-lim, lim)
    a.grid(axis="x", color=GRID); a.set_axisbelow(True)
    a.text(-lim, len(items) - 0.2, "◀ " + labels[0], fontsize=11, color=SRC, fontweight="bold"); a.text(lim, len(items) - 0.2, labels[1] + " ▶", fontsize=11, color=BLUE, fontweight="bold", ha="right")


os.makedirs(OUT, exist_ok=True)

# 1: the idea
fig = new()
head(fig, "What a station hears = source × road × room", "We want only the source, so the road (distance) and the room (ground under the station) have to come out first")
a = fig.add_axes([0.04, 0.08, 0.92, 0.72]); a.set_xlim(0, 12.8); a.set_ylim(0, 6); a.axis("off")
a.add_patch(Polygon([[0.6, 0.8], [2.6, 4.6], [4.6, 0.8]], color="#e3e1d8", lw=0))
for i, r in enumerate([0.45, 0.85, 1.25]): a.add_patch(Circle((2.6, 4.3), r, fill=False, ec=SRC, lw=2, alpha=0.85 - 0.22 * i))
a.add_patch(Circle((2.6, 4.3), 0.2, color=SRC))
a.text(2.6, 0.35, "SOURCE: what we want", ha="center", fontsize=14, fontweight="bold", color=INK)
for x, nm, room in [(6.6, "near station", GRAY), (11.0, "far station", GOOD)]:
    a.add_patch(Polygon([[x - 0.3, 1.6], [x, 2.2], [x + 0.3, 1.6]], color=INK))
    a.add_patch(FancyBboxPatch((x - 0.7, 1.2), 1.4, 0.38, boxstyle="round,pad=0.02,rounding_size=0.08", color=room, alpha=0.55, lw=0))
    a.text(x, 0.75, nm, ha="center", fontsize=12.5, color=INK2)
    a.plot([2.8, x], [4.2, 2.25], color=INK, lw=1.4, ls=(0, (5, 4)))
a.text(7.0, 4.4, "ROAD", fontsize=15, fontweight="bold", color=INK); a.text(7.0, 3.95, "fades with distance: spreading + rock soaking it up\n(more at high pitch)", fontsize=12.5, color=INK2, va="top")
a.text(11.0, 0.25, "ROOM: soft ground = louder", ha="center", fontsize=12.5, fontweight="bold", color=INK)
foot(fig, "Model per band (1–2, 2–4, 4–8, 8–16 Hz): log10 A = source + site − N log10 R − K R. " + SRCS)
save(fig, "01_idea.png")

# 2: each station sees one distance
fig = new()
head(fig, "Why the first fit failed (1): each station sees one distance", "Most su are near the summit: is LON quiet because it is far, or because of its ground? The fit cannot tell")
a = fig.add_axes([0.1, 0.17, 0.52, 0.6]); st = D["stations"]
for i, s in enumerate(st):
    a.plot([s["p10"], s["p90"]], [i, i], color=BLUE, lw=9, alpha=0.35, solid_capstyle="round"); a.plot(s["p50"], i, "o", color=BLUE, ms=9)
a.set_yticks(range(len(st)), [s["sta"] for s in st]); a.set_xlim(0, 16); a.set_xlabel("km from the su to the station (middle 80%, dot = median)")
a.grid(axis="x", color=GRID); a.set_axisbelow(True)
card(fig, 0.68, 0.2, 0.28, 0.56, "First fit: attenuation K", [(f"{BN[b]}   " + ("positive" if D["first_K"][b] > 0 else "NEGATIVE"), GOOD if D["first_K"][b] > 0 else BAD, D["first_K"][b] <= 0) for b in BANDS]
     + [("Negative = shaking grows\nwith distance: impossible", MUTED, False)])
foot(fig, "su with a catalog location, 4–8 Hz rows. " + SRCS)
save(fig, "02_distance.png")

# 3: weak far readings dropped
fig = new()
head(fig, "Why the first fit failed (2): weak far readings were dropped", f"Readings under {D['snr_min']:.0f} dB were thrown out, so far stations kept only the loud events and looked too loud")
a = fig.add_axes([0.08, 0.17, 0.55, 0.58]); bins = D["cens"]["bins"]; lab = [f"{bins[i]}–{bins[i + 1]} km" for i in range(len(bins) - 1)]
x = np.arange(len(lab)); w = 0.38
for j, (b, c) in enumerate([("1-2", GRAY), ("8-16", BAD)]):
    v = 100 * np.array(D["cens"]["share"][b]); a.bar(x + (j - 0.5) * w, v, w, color=c, label=BN[b])
    for xx, vv in zip(x + (j - 0.5) * w, v): a.text(xx, vv + 1, f"{vv:.0f}%", ha="center", fontsize=11, color=INK2)
a.set_xticks(x, lab); a.set_ylim(0, 60); a.set_ylabel("readings too weak"); a.yaxis.set_major_formatter(lambda q, _: f"{q:.0f}%")
a.legend(frameon=False, fontsize=12, loc="upper left"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
card(fig, 0.68, 0.2, 0.28, 0.56, "The fix", [("Keep weak readings as", INK, True), ("“at most this loud”", INK, True),
     ("(a censored fit uses them", INK2, False), ("as upper limits)", INK2, False), (f"{D['fit2']['8-16']['n_cens']:,} such readings at 8–16 Hz", MUTED, False)])
foot(fig, "su station readings with band SNR below 10 dB, by source–station distance. " + SRCS)
save(fig, "03_weak.png")

# 4: coda site terms
fig = new()
head(fig, "First fix tried: the room, from earthquake echoes (coda)", f"Late echoes (coda, {D['coda']['win'][0]}–{D['coda']['win'][1]} s after the first peak) spread evenly through the mountain, so station differences there are the ground only")
a = fig.add_axes([0.1, 0.17, 0.5, 0.57])
cs = sorted([(k.split(".")[1], v) for k, v in D["coda"]["site"]["4-8"].items()], key=lambda t: t[1])
divbars(a, cs, 0.45, ["quieter ground", "louder ground"]); a.set_xlabel("site term 4–8 Hz, log10 (0.3 ≈ 2× louder)")
card(fig, 0.68, 0.2, 0.28, 0.56, "Local earthquakes used", [(f"{BN[b]}   {D['coda']['n_eq'][b]:,}", INK, True) for b in BANDS]
     + [("Theory: late echoes are the", INK2, False), ("same everywhere. Tested next.", INK2, False)])
foot(fig, "Coda RMS of the eq anchors, event + station least squares, station terms average 0. " + SRCS)
save(fig, "04_coda.png")


# 5: coda window test
fig = new()
head(fig, "The echoes still fade with distance, at every lapse time", "Drop of coda amplitude per doubling of distance, earthquake anchors; 0% would mean distance-free, as the coda method assumes")
a = fig.add_axes([0.08, 0.17, 0.6, 0.6]); wins = ["20-40", "40-80", "60-100", "80-140"]; cols = [BLUE, GOOD, AMB, BAD]; w = 0.2
for j, (b, c) in enumerate(zip(BANDS, cols)):
    for i, wn in enumerate(wins):
        r = next((x for x in D["coda"]["test"] if x["band"] == b and x["win"] == wn and x.get("drop") is not None), None)
        if r is None:
            a.text(i + (j - 1.5) * w, 1, "–", ha="center", color=MUTED, fontsize=11); continue
        lo, hi = [1 - 10 ** (s * np.log10(2)) for s in r["ci"]]
        a.bar(i + (j - 1.5) * w, 100 * r["drop"], w * 0.9, color=c, label=BN[b] if i == 0 else None)
        a.plot([i + (j - 1.5) * w] * 2, [100 * hi, 100 * lo], color=INK, lw=1)
        a.text(i + (j - 1.5) * w, -6, str(r["n"]), ha="center", fontsize=9, color=MUTED)
a.axhline(0, color=INK, lw=1); a.set_xticks(range(4), [f"{x} s" for x in wins]); a.set_ylabel("drop per doubling of distance"); a.set_ylim(-9, 50)
a.yaxis.set_major_formatter(lambda q, _: f"{q:.0f}%"); a.legend(frameon=False, fontsize=11, ncol=4, loc="upper right"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.text(-0.45, -8.5, "small numbers = earthquakes used", fontsize=9, color=MUTED)
card(fig, 0.72, 0.2, 0.25, 0.56, "Why", [("Volcano scatters strongly:", INK, True), ("energy evens out slowly,", INK, True), ("not before the coda", INK, True), ("sinks into the noise", INK, True), ("Coda site terms keep", INK2, False), ("distance: not used", INK2, False)])
foot(fig, "Within-event slope of log10 coda RMS (noise-subtracted) vs log10 distance; bars = 95% bootstrap over events; '–' = fewer than 20 events. path_site.py codawin. " + SRCS)
save(fig, "05_coda_test.png")

# 6: earthquake site terms
fig = new()
head(fig, "Better: earthquakes happen all around the mountain", "Each station records earthquakes over a much wider range of distances than su, so ground and distance separate")
a = fig.add_axes([0.1, 0.17, 0.5, 0.6]); st = D["stations"]
for i, s in enumerate(st):
    a.plot([s["eq_p10"], s["eq_p90"]], [i + 0.17, i + 0.17], color=AMB, lw=7, alpha=0.6, solid_capstyle="round")
    a.plot([s["p10"], s["p90"]], [i - 0.17, i - 0.17], color=BLUE, lw=7, alpha=0.6, solid_capstyle="round")
a.set_yticks(range(len(st)), [s["sta"] for s in st]); a.set_xlim(0, 36); a.set_xlabel("km from source to station (middle 80%)")
a.grid(axis="x", color=GRID); a.set_axisbelow(True)
a.text(36, len(st) - 0.4, "earthquakes", color=AMB, ha="right", fontsize=12, fontweight="bold"); a.text(36, len(st) - 0.9, "su", color=BLUE, ha="right", fontsize=12, fontweight="bold")
sh = D["eq"]["split_half"]
card(fig, 0.68, 0.2, 0.28, 0.56, f"{min(D['eq']['n_eq'].values())}–{max(D['eq']['n_eq'].values())} ComCat earthquakes",
     [("Same answer from two halves", INK, True), (f"r = {min(sh.values()):.2f}–{max(sh.values()):.2f}", GOOD, True), ("Flat with distance on", INK, True),
      ("held-out earthquakes (±0.07)", GOOD, True), ("Site terms held fixed in su fit", INK2, False)])
foot(fig, "ComCat hypocentres (depth, hypocentral distance), epicentre within 40 km, >= 4 stations >= 10 dB. path_site.py eqsite. " + SRCS)
save(fig, "06_eq_site.png")

# 7: the gain bug at PANH
fig = new()
head(fig, "A bug we found at PANH: the sensor change was removed twice", "Station gain terms from the trend work were built on counts; our amplitudes are already m/s with each sensor's sensitivity")
a = fig.add_axes([0.08, 0.17, 0.58, 0.6]); g = D["gain"]; ys = [int(y) for y in g["years"]]
a.plot(ys, [g["with_gain"].get(str(y), np.nan) for y in ys], color=BAD, lw=2.6, marker="o", label="with gain terms")
a.plot(ys, [g["no_gain"].get(str(y), np.nan) for y in ys], color=INK, lw=2.6, marker="o", label="without (now used)")
a.axvline(2018.7, color=AMB, lw=2, ls=(0, (5, 4))); a.text(2018.8, 0.33, "sensor swap\nSep 2018", color=AMB, fontsize=11, va="top")
a.axhspan(-0.1, 0.1, color=GOOD, alpha=0.12, lw=0); a.axhline(0, color=AX, lw=1)
a.set_ylim(-0.65, 0.45); a.set_ylabel("PANH leftover, su, 2–4 Hz (log10)"); a.legend(frameon=False, fontsize=11, loc="lower left"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
m = D["panh_meta"]["PANH"]
card(fig, 0.7, 0.2, 0.27, 0.56, "PANH, Panhandle Gap (FDSN)", [(f"{m['elev_m']:,} m, 9 km E of summit", INK, True), ("Vault in a hut on a talus ridge", INK2, False),
     ("2007–2018: Guralp CMG-6T", INK2, False), ("2018– : Trillium Compact", INK2, False),
     (f"gain-term step {g['term_step']}", BAD, True), (f"= sensitivity step {g['sensitivity_step']}", BAD, True)])
foot(fig, "Median residual of su station readings >= 10 dB per year; earthquakes show the same step with gain terms (−0.25 -> +0.20) and none without. src/source/panh_check.py. " + SRCS)
save(fig, "07_gain_bug.png")
# 5: the test, before / after
fig = new()
head(fig, "The test: after cleaning, distance stops mattering", "Held-out events where every station heard the event clearly; line = median leftover per distance bin (log10, 0.1 ≈ 26%)")
for i, b in enumerate(BANDS):
    c = D["check"][b]; a = fig.add_axes([0.07 + (i % 2) * 0.47, 0.49 - (i // 2) * 0.36, 0.4, 0.27])
    r = [p["r"] for p in c["raw"]]
    a.axhspan(-0.1, 0.1, color=GOOD, alpha=0.12, lw=0); a.axhline(0, color=AX, lw=1)
    a.plot(r, [p["med"] for p in c["raw"]], color=GRAY, lw=2.4, marker="o", ms=5, label="before")
    a.plot(r, [p["med"] for p in c["after"]], color=INK, lw=2.6, marker="o", ms=5, label="after")
    a.set_xscale("log"); a.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20 km"]); a.set_ylim(-0.65, 0.65)
    a.set_title(f"{BN[b]}   spread {c['std_raw']} → {c['std_after']}", loc="left", fontsize=13, fontweight="bold", color=INK)
    if i == 0: a.legend(frameon=False, fontsize=11, loc="lower left", ncol=2)
foot(fig, "Model fitted on even events, tested on odd ones (complete station sets, >= 4 stations). Green band = flat (±0.1). " + SRCS)
save(fig, "08_test.png")

# 6: report card
fig = new()
head(fig, "Report card: 1–2, 2–4 and 4–8 Hz pass", "Earthquake site terms, no gain terms. 8–16 Hz just misses at far stations")
for i, b in enumerate(BANDS):
    c, f = D["check"][b], D["fit2"][b]; mx = max(abs(p["med"]) for p in c["after"]); flat = mx <= 0.1
    x0 = 0.04 + i * 0.235; box(fig, x0, 0.12, 0.215, 0.64, "#e2f3e9" if flat else "#f8e6e1")
    fig.text(x0 + 0.02, 0.72, BN[b], fontsize=22, fontweight="bold", color=INK, va="top")
    fig.text(x0 + 0.02, 0.645, "PASS" if flat else ("JUST MISSES" if mx < 0.12 else "NOT YET"), fontsize=13, fontweight="bold", color=GOOD if flat else BAD, va="top")
    for j, (ok, t) in enumerate([(f["K"] > 0, "fades with distance"), (flat, "flat after cleaning" if flat else f"off by up to {mx:.2f}"),
                                 (c["std_after"] < c["std_raw"], f"spread {c['std_raw']} → {c['std_after']}")]):
        fig.text(x0 + 0.02, 0.55 - j * 0.09, ("✓  " if ok else "✗  "), fontsize=15, fontweight="bold", color=GOOD if ok else BAD, va="top")
        fig.text(x0 + 0.05, 0.55 - j * 0.09, t, fontsize=13, color=INK, va="top")
    fig.text(x0 + 0.02, 0.17, f"{c['n_events']:,} test events", fontsize=11, color=MUTED)
foot(fig, "Pass = attenuation positive, held-out leftover within ±0.1 at every distance, leftover spread below raw. " + SRCS)
save(fig, "09_card.png")


# 10: near distance and weak events
fig = new()
head(fig, "Close sources are fine; weak events are the caveat", "Held-out complete events: near bins within ±0.1; height above the station and location quality change almost nothing")
nb = D["near"]["bands"]["4-8"]
a = fig.add_axes([0.07, 0.17, 0.42, 0.58])
for key, c, lab in [("epi", GRAY, "map distance"), ("R3", INK, "3-D distance (source height from DEM)")]:
    bb = nb[key]["bins"]; a.plot([max(x["r"], 1.4) for x in bb], [x["med"] for x in bb], color=c, lw=2.6, marker="o", label=lab)
a.axhspan(-0.1, 0.1, color=GOOD, alpha=0.12, lw=0); a.axhline(0, color=AX, lw=1); a.set_xscale("log"); a.set_xticks([1, 2, 5, 10, 20], ["1", "2", "5", "10", "20 km"])
a.set_ylim(-0.4, 0.4); a.set_ylabel("leftover, 4–8 Hz (log10)"); a.legend(frameon=False, fontsize=10.5, loc="lower left"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_title("Complete events: distance done right", loc="left", fontsize=13, fontweight="bold", color=INK)
b2 = fig.add_axes([0.57, 0.17, 0.39, 0.58]); cs = D["near"]["censored_share"]; labs = ["none", "up to 1/3", "over 1/3"]; x = np.arange(3); w = 0.2
for j, (b, c) in enumerate(zip(BANDS, [BLUE, GOOD, AMB, BAD])):
    v = [cs[b].get(l, np.nan) for l in labs]; b2.bar(x + (j - 1.5) * w, v, w * 0.9, color=c, label=BN[b])
b2.axhline(0, color=INK, lw=1); b2.set_xticks(x, ["no\nstation", "≤ 1/3 of\nstations", "> 1/3 of\nstations"]); b2.set_ylabel("leftover of the stations that heard it")
b2.set_title("Stations too weak in the event:", loc="left", fontsize=13, fontweight="bold", color=INK); b2.legend(frameon=False, fontsize=10, ncol=2, loc="upper left")
b2.grid(axis="y", color=GRID); b2.set_axisbelow(True)
foot(fig, f"Source height median {D['near']['src_elev_med']} km, {D['near']['dz_med']} km above the station; location spread median {D['near']['spread_med']} km. Right: events where many stations were under 10 dB look too loud at the rest (selection), so step 2 uses events with at most 1/3 of stations too weak. src/source/near_check.py. " + SRCS)
save(fig, "10_near.png")
# 7: station leftovers
fig = new()
head(fig, "What is left per station", "At 4–8 Hz PANH (−0.22) and PARA (−0.15) stay a little quiet; at 2–4 Hz PANH is at 0. PARA has a small winter dip (snow at Paradise?)")
a = fig.add_axes([0.1, 0.17, 0.5, 0.57])
lb = sorted(D["check"]["4-8"]["by_station"].items(), key=lambda t: t[1])
divbars(a, lb, 0.4, ["quieter than predicted", "louder than predicted"]); a.set_xlabel("median leftover per station, 4–8 Hz, log10 (−0.3 ≈ half as loud)")
card(fig, 0.68, 0.2, 0.28, 0.56, "Also left over", [("One station reading still", INK, True), ("varies about 2×", INK, True), ("after cleaning", INK, True),
     ("So source features must", INK2, False), ("combine several stations", INK2, False)])
foot(fig, "Held-out complete events, earthquake site terms. Leftover scatter per reading 0.31–0.37 log10. " + SRCS)
save(fig, "11_leftover.png")

# 8: Q trade-off
fig = new()
head(fig, "Cleaning works, but Q is not a result", "Both columns clean the data equally well (same leftover spread) but give very different Q: the model is a correction only")
a = fig.add_axes([0.06, 0.16, 0.88, 0.58]); a.axis("off")
cols = ["", "spreading 0.5 (surface waves)", "spreading 1.0 (body waves)"]
for j, t in enumerate(cols): a.text([0.0, 0.2, 0.6][j], 0.95, t, fontsize=14, fontweight="bold", color=INK, va="top")
for i, b in enumerate(BANDS):
    y = 0.75 - i * 0.2; a.axhline(y + 0.08, color=GRID, lw=1); a.text(0.0, y, BN[b], fontsize=16, fontweight="bold", color=INK, va="center")
    for j, t in enumerate(D["trade"][b]):
        a.text([0.2, 0.6][j], y, f"Q {t['Q']}" if t["Q"] else "no Q (K < 0)", fontsize=16, color=BAD if not t["Q"] else INK, va="center", fontweight="bold")
        a.text([0.2, 0.6][j] + 0.2, y, f"leftover spread {t['std']}", fontsize=13, color=INK2, va="center")
foot(fig, "Held-out complete events, coda site terms fixed; Q = π f log10(e) / (K v), v = 2 km/s assumed. " + SRCS)
save(fig, "12_q.png")


# 13: summary
fig = new()
head(fig, f"What we can use: a clean source level for {D['n_spectra']:,} events, 1–8 Hz", "Next, step 2: source features measured from the cleaned data")
items = [("Works", GOOD, "Site terms from about 390 earthquakes all around the mountain; weak readings kept as upper limits; no gain terms on m/s data; 1–2, 2–4 and 4–8 Hz flat with distance on held-out events."),
         ("Not yet", BAD, "8–16 Hz off at far stations; Q cannot be quoted; one reading still varies about 2×; events where many stations are too weak are less reliable."),
         ("Step 2", BLUE, "Spectrum shape of the source; source duration (distance -> 0); rise time at the nearest station; number of impacts; moving source. Each tested before clustering.")]
for k, (t1, col, body) in enumerate(items):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.22, 0.29, 0.54, TINT)
    fig.text(x0 + 0.018, 0.72, t1, fontsize=19, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.63, textwrap.fill(body, 30), fontsize=15, color=INK2, va="top", linespacing=1.55)
foot(fig, "Output: /data/wsd01/ak287/source/source_spectra.parquet (event source level per band). Code: src/source/path_site.py (amps, coda, codawin, eqsite, fit2), panh_check.py, near_check.py.")
save(fig, "13_summary.png")
