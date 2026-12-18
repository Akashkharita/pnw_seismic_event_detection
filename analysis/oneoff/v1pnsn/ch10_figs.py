import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch10_final_output"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834", "far_eq": "#8a5cc7", "noise": "#9a9993"}; AMB, BAD, TINT = "#eda100", "#d03b3b", "#f4f3ee"
NAME = {"su": "surface event", "eq": "earthquake", "px": "explosion", "far_eq": "distant earthquake", "noise": "noise"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="FINAL CATALOG"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def arrow(fig, a, b):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=20, lw=2, color=INK2))
pc = lambda v, d=0: f"{100 * v:.{d}f}%"
c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "t_onset", "lat", "M", "u90_km", "trend_usable", "lo2_hum_day", "rcs_degraded", "label_uncertain", "in_training", "pnsn_evid", "comcat_id", "far_quake", "p_blast", "lf_pct", "network_era"])
cnt = c.label.value_counts(); N = len(c)

# ---------- 1: pipeline ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "From 16 years of data to one catalog", "Every UW/CC station within 22 km of the summit, January 2010 to December 2025")
st = [("Data", "94,240 station-\ndays (of 102,086\ntried)"),
      ("Detect", "QuakeXNet, 100 s\nwindows every 10 s:\n10.56 million single-\nstation detections"),
      ("Associate", "group by peak time,\n≥ 3 stations, merge\nghosts: 1,553,791\nevents"),
      ("Label", "event-level\nclassifier + distant-\nquake flag + blast\nscore"),
      ("Locate", "median of three\nonset methods: 45%\nof surface events"),
      ("Size", "local magnitude\nfrom 3 nearest\nstations: 99.9%\nof events")]
for k, (t1, body) in enumerate(st):
    x0 = 0.04 + k * 0.16; box(fig, x0, 0.47, 0.14, 0.28, TINT if k < 2 else "#eaf1fb")
    fig.text(x0 + 0.01, 0.73, t1, fontsize=13.5, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.01, 0.675, body, fontsize=12, color=INK2, va="top", linespacing=1.4)
    if k < 5: arrow(fig, (x0 + 0.14, 0.61), (x0 + 0.16, 0.61))
fig.text(0.04, 0.3, "Every step was checked against independent catalogs (PNSN analysts, USGS ComCat, ESEC landslides, mapped flows)\n"
         "rather than against our own labels; each check and its limits sit in the earlier chapters.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
fig.text(0.04, 0.18, f"Output: one row per event, 53 columns: /data/wsd01/ak287/final/catalog.parquet (+ csv.gz), README data/catalog/README.md.", fontsize=12.5, color=INK2, va="top")
foot(fig, "Failed station-days: mostly no data at the archive. Code: src/daily_detection_gpu.py, associate_catalog.py, retrain/, locate/, magnitude/, catalog/final_catalog.py.")
fig.savefig(f"{OUT}/1_pipeline.png"); plt.close(fig)

# ---------- 2: in numbers ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The catalog in numbers", f"{N:,} events, 2010–2025. Counts per year by label; dashed lines mark when stations were added")
a = fig.add_axes([0.07, 0.2, 0.58, 0.55]); yr = c.t_onset.dt.year; tab = pd.crosstab(yr, c.label)
bot = np.zeros(len(tab))
for l in ["su", "eq", "noise", "far_eq", "px"]:
    a.bar(tab.index, tab[l].values, 0.8, bottom=bot, color=COL[l], label=NAME[l]); bot += tab[l].values
for x, lab in ((2017.95, "Dec 2017"), (2020.6, "Aug 2020"), (2022.7, "Sep 2022")):
    a.axvline(x, color=INK, lw=1.2, ls=(0, (4, 3))); a.text(x - 0.1, bot.max() * 1.03, lab, fontsize=10, ha="right", color=INK2)
a.set_ylim(0, bot.max() * 1.12); a.yaxis.set_major_formatter(lambda q, _: f"{q / 1000:.0f}k"); a.set_ylabel("events per year")
a.legend(frameon=False, fontsize=11, loc="upper left"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
t = fig.add_axes([0.7, 0.2, 0.28, 0.55]); t.axis("off")
for k, l in enumerate(["su", "eq", "px", "far_eq", "noise"]):
    y = 0.95 - k * 0.15
    t.text(0, y, f"{cnt[l]:,}", fontsize=19, fontweight="bold", color=COL[l], va="top"); t.text(0, y - 0.075, f"{NAME[l] if l == 'noise' else NAME[l] + 's'} ({pc(cnt[l] / N, 1)})", fontsize=11.5, color=INK2, va="top")
fig.text(0.04, 0.1, "Yearly counts rise when stations were added, so raw counts are not a trend. Trend analyses use the sensor-stable subset or a\n"
         "magnitude cut on a fixed station set (later chapters).", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "Final catalog column label; network_era for the station additions.")
fig.savefig(f"{OUT}/2_numbers.png"); plt.close(fig)

# ---------- 3: a row ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What one row holds", "53 columns in seven groups; a README explains each column and what to trust")
G = [("Time", "onset and catalog time (UTC),\nlocal hour, weekday"),
     ("Label", "label, p_su / p_eq / p_px,\nmargin, uncertain flag,\np_blast, far_quake"),
     ("Detection", "stations, n_det, n_snr10,\nloudest station and its distance"),
     ("Location", "lat, lon, methods, spread,\n50% / 90% radius, sector"),
     ("Magnitude", "M, M_unc, stations used, which\nlocation the distance came from"),
     ("Cross-match", "PNSN event id and type,\nComCat id and magnitude"),
     ("Quality flags", "network era, LO2 hum day, RCS\ndegraded month, in training,\ntrend_usable, lf_pct review list")]
for k, (t1, body) in enumerate(G):
    col, row = k % 4, k // 4; x0 = 0.04 + col * 0.237; y0 = 0.47 - row * 0.31
    box(fig, x0, y0, 0.22, 0.28, TINT if k < 6 else "#fff3d6")
    fig.text(x0 + 0.012, y0 + 0.255, t1, fontsize=14, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.012, y0 + 0.19, body, fontsize=11.5, color=INK2, va="top", linespacing=1.4)
mt = [("matched to a PNSN event", c.pnsn_evid.notna().sum()), ("matched to ComCat", c.comcat_id.notna().sum()), ("with a location", c.lat.notna().sum())]
x0 = 0.04 + 3 * 0.237; box(fig, x0, 0.16, 0.22, 0.28, "#eaf1fb")
for k, (lab, v) in enumerate(mt):
    fig.text(x0 + 0.012, 0.42 - k * 0.085, f"{v:,}", fontsize=16, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.012, 0.385 - k * 0.085, lab, fontsize=10.5, color=INK2, va="top")
foot(fig, "data/catalog/README.md; src/catalog/final_catalog.py.")
fig.savefig(f"{OUT}/3_row.png"); plt.close(fig)

# ---------- 4: first vs final ----------
v = pd.read_parquet(f"{R0}/data/master_catalog.parquet", columns=["most_common_class"]).most_common_class.value_counts()
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "First catalog vs final catalog", "What changed between the catalog we started from and the one we deliver")
rows = [("Events", f"{v.sum():,}", f"{N:,}"),
        ("Event time vs PNSN arrival", "48 s early; ~35% within ±15 s", "25 s after; ~80% within ±15 s"),
        ("Association", "first-window start time", "peak time, ghost merge"),
        ("Labels", "station vote; ties broken\nalphabetically", "event-level classifier\n+ clean-up"),
        ("Explosions", f"{v.get('px', 0):,} ({pc(v.get('px', 0) / v.sum(), 1)})", f"{cnt['px']:,} ({pc(cnt['px'] / N, 1)}), 91% in work hours"),
        ("Classes", "su, eq, px", "su, eq, px, distant eq, noise"),
        ("Surface events located", "16% (ENVELOC)", "45% (median of 3), 90% radius"),
        ("Magnitude", "none", "calibrated ML, 99.9%"),
        ("Quality flags", "none", "uncertain label, era, sensor flags")]
a = fig.add_axes([0.04, 0.08, 0.92, 0.74]); a.axis("off"); a.set_xlim(0, 1); a.set_ylim(0, 1)
a.text(0.0, 0.97, "", fontsize=12); a.text(0.3, 0.97, "first catalog (v1)", fontsize=13, fontweight="bold", color=MUTED, va="center"); a.text(0.64, 0.97, "final catalog", fontsize=13, fontweight="bold", color=COL["su"], va="center")
for k, (lab, o, n) in enumerate(rows):
    y = 0.88 - k * 0.1
    if k % 2 == 0: a.add_patch(plt.Rectangle((-0.01, y - 0.05), 1.0, 0.1, color=TINT, lw=0))
    a.text(0.0, y, lab, fontsize=13, fontweight="bold", color=INK, va="center"); a.text(0.3, y, o, fontsize=12, color=INK2, va="center", linespacing=1.2)
    a.text(0.64, y, n, fontsize=12, color=INK, va="center", linespacing=1.2)
foot(fig, "First catalog: data/master_catalog.parquet (v1, most_common_class). Timing: earlier association chapter. Final: /data/wsd01/ak287/final/catalog.parquet.")
fig.savefig(f"{OUT}/4_first_vs_final.png"); plt.close(fig)

# ---------- 5: how to use ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How to use it safely", "Flags in every row, and four rules")
fl = [("label_uncertain", c.label_uncertain.mean(), "top two classes within 0.5"), ("lo2_hum_day", c.lo2_hum_day.mean(), "LO2 had 1–2 Hz noise that day"),
      ("rcs_degraded", c.rcs_degraded.mean(), "RCS months Nov 2024 – Jan 2025"), ("in_training", c.in_training.mean(), "event was in classifier training"),
      ("trend_usable", c.trend_usable.mean(), "sensor-stable RCS + LO2 subset")]
a = fig.add_axes([0.17, 0.2, 0.3, 0.55]); y = np.arange(len(fl))[::-1]
a.barh(y, [f_[1] for f_ in fl], 0.6, color=[BAD, AMB, AMB, MUTED, COL["px"]])
for yy, f_ in zip(y, fl): a.text(f_[1] + 0.005, yy, pc(f_[1], 1), va="center", fontsize=12)
a.set_yticks(y, [f_[0] for f_ in fl], fontsize=11.5); a.xaxis.set_major_formatter(lambda q, _: pc(q)); a.set_xlim(0, 0.3); a.grid(axis="x", color=GRID); a.set_axisbelow(True)
a.set_title("Share of events flagged", loc="left", fontsize=13.5, fontweight="bold", color=INK)
t = fig.add_axes([0.5, 0.15, 0.48, 0.62]); t.axis("off")
rules = [("Trends:", "do not count raw events; use trend_usable or a\nmagnitude cut on a fixed station set."),
         ("Labels:", "about one in five is uncertain; weak events'\nsu/eq split depends on which stations ran."),
         ("Locations:", "only about a third of events; read the 90% radius,\nand treat 4-station radii as unknown."),
         ("Magnitudes:", "earthquakes without a location are sized from\nthe summit and come out too small.")]
for k, (r1, r2) in enumerate(rules):
    yy = 0.97 - k * 0.24
    t.text(0, yy, r1, fontsize=14, fontweight="bold", color=INK, va="top"); t.text(0, yy - 0.065, r2, fontsize=12.5, color=INK2, va="top", linespacing=1.4)
foot(fig, "Flags: final catalog columns; rules: data/catalog/README.md and the earlier chapters.")
fig.savefig(f"{OUT}/5_how_to_use.png"); plt.close(fig)

# ---------- 6: where next ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Delivered, and what comes next", "The catalog is built; sharing it widely waits for the last robustness checks")
cols3 = [("Delivered", COL["px"], "• final catalog: parquet + csv.gz,\n  1.55 M events, 53 columns\n• README: every column and\n  what to trust\n• code for every step in the repo\n• checks against PNSN, ComCat,\n  ESEC and flow catalogs"),
         ("Science on top", COL["su"], "• precursors before large\n  surface events\n• seasonal and glacier patterns\n• low-frequency earthquakes\n  near the summit\n• transfer to other Cascade\n  volcanoes (St Helens, Hood)"),
         ("Not yet done", BAD, "• SeisBench data product\n  (waveforms + metadata):\n  planned after robustness\n• event-level stage not tested\n  at other volcanoes\n• 4-station location radii\n  need a floor")]
for k, (t1, col, body) in enumerate(cols3):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.2, 0.29, 0.58, TINT)
    fig.patches.append(FancyBboxPatch((x0, 0.765), 0.29, 0.012, boxstyle="square,pad=0", transform=fig.transFigure, color=col, lw=0))
    fig.text(x0 + 0.018, 0.74, t1, fontsize=15, fontweight="bold", color=col, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Science chapters follow. Catalog: /data/wsd01/ak287/final/catalog.parquet; README data/catalog/README.md.")
fig.savefig(f"{OUT}/6_next.png"); plt.close(fig)
print("ok")
