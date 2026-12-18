exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_head.py").read())
import sys, scipy.signal as ss
from scipy.ndimage import uniform_filter1d
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
from pick_summit import STATIONS
SD = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/mag"
al, be, ga = coef["alpha"], coef["beta"], coef["gamma"]
# term colours: measured / from all events / from earthquake fit / from location
CM, CG, CF, CL = COL["su"], "#8a6d1f", COL["eq"], "#2f8f8f"
e = pd.read_csv(f"{SD}/ex_amps.csv").sort_values("R").reset_index(drop=True)
near = e[e.snr_db >= 6].head(3).copy(); Mev = near.Mj.median()
EV = dict(lat=46.84727, lon=-121.77292)
coslat = np.cos(np.radians(46.853)); kx = lambda la, lo: ((lo + 121.7603) * 111.32 * coslat, (la - 46.853) * 110.57)

def put(fig, x, y, parts, fs):
    """Write coloured text pieces left to right; returns end x."""
    r = fig.canvas.get_renderer()
    for t, col in parts:
        tt = fig.text(x, y, t, fontsize=fs, color=col, va="center", fontweight="bold" if col != INK2 else "normal")
        x += tt.get_window_extent(r).width / fig.bbox.width
    return x

# ---------------- a1: the equation ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The magnitude equation", "Every station turns its own reading into a magnitude; the event takes the middle of its 3 nearest stations")
fig.canvas.draw()
parts = [("M = ( ", INK), ("log₁₀A", CM), (" − ", INK), ("c", CG), (" − ", INK), ("site", CF), (" + ", INK), ("β", CF), ("·", INK),
         ("log₁₀R", CL), (" + ", INK), ("γ", CF), ("·", INK), ("R", CL), (" ) / ", INK), ("α", CF)]
r = fig.canvas.get_renderer(); tmp = [fig.text(0, 0, t, fontsize=30, fontweight="bold") for t, _ in parts]
w = sum(t.get_window_extent(r).width for t in tmp) / fig.bbox.width
for t in tmp: t.remove()
fs = 30 * min(1, 0.9 / w); put(fig, 0.5 - w * fs / 30 / 2, 0.69, parts, fs)
cards = [("A", "amplitude", "peak ground velocity\nat the station", "measured", CM),
         ("c", "station gain", "how loud the instrument\nreads, each quarter", "all 1.5 M events,\npinned to LO2", CG),
         ("site", "station site", "a fixed constant\nper station", "fit on earthquakes", CF),
         ("R", "distance", "event to station", "event location", CL),
         ("β, γ", "distance loss", "how fast amplitude\nfalls with distance", "fit on earthquakes", CF),
         ("α", "size step", "amplitude change\nper magnitude unit", "fit on earthquakes", CF)]
for k, (sym, name, what, src, col) in enumerate(cards):
    x0 = 0.04 + k * 0.158; box(fig, x0, 0.2, 0.145, 0.36, TINT)
    fig.text(x0 + 0.01, 0.535, sym, fontsize=24, fontweight="bold", color=col, va="top")
    fig.text(x0 + 0.01, 0.455, name, fontsize=13, fontweight="bold", color=INK, va="top")
    fig.text(x0 + 0.01, 0.405, what, fontsize=11, color=INK2, va="top", linespacing=1.35)
    fig.text(x0 + 0.01, 0.29, src, fontsize=10.5, color=col, va="top", fontweight="bold", linespacing=1.3)
for t, col, x in [("■ measured", CM, 0.04), ("■ from all events", CG, 0.17), ("■ from the earthquake fit", CF, 0.34), ("■ from the location", CL, 0.55)]:
    fig.text(x, 0.12, t, fontsize=11.5, color=col, fontweight="bold")
foot(fig, "One slide per term follows: A, R, c, then α, β, γ and site from the earthquake fit.")
fig.savefig(f"{OUT}/a1_equation.png"); plt.close(fig)

# ---------------- a2: A ----------------
z = np.load(f"{SD}/ev/wave/v2_873042.npz"); FS, PRE = 50, 110
SOS = ss.butter(4, [1, 20], "bandpass", fs=FS, output="sos")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Term A: the amplitude", "Peak vertical ground velocity, 1–20 Hz, in a window around the event; kept only if it stands above the noise")
st = list(z["stations"])
for k, (ns, dist_) in enumerate([("UW.STAR", 1.9), ("UW.LO2", 11.1)]):
    i = st.index(ns); f = ss.sosfiltfilt(SOS, z["vel"][i, 2].astype(np.float64) * z["amp"][i]) * 1e6
    t = np.arange(len(f)) / FS - PRE; e2 = (f / 1e6) ** 2; rms = np.sqrt(uniform_filter1d(e2, 2 * FS))
    sw = (t >= -20) & (t <= 60); nw = (t >= -100) & (t <= -30); j = np.argmax(np.abs(np.where(sw, f, 0)))
    snr = 20 * np.log10(rms[sw].max() / np.median(rms[nw]))
    a = fig.add_axes([0.07, 0.47 - k * 0.3, 0.6, 0.24])
    a.axvspan(-100, -30, color="#eeeeea", lw=0); a.axvspan(-20, 60, color="#eaf1fb", lw=0)
    a.plot(t, f, color=INK2, lw=0.6); a.plot(t[j], f[j], "o", ms=10, color=CM, mec="white", zorder=5)
    a.annotate(f"A = {abs(f[j]):.2f} µm/s", (t[j], f[j]), (t[j] + 8, f[j] * 0.9), fontsize=12, color=CM, fontweight="bold", va="center")
    a.set_xlim(-100, 70); lim = abs(f[j]) * 1.25; a.set_ylim(-lim, lim); a.tick_params(labelsize=10)
    a.text(0.0, 1.03, f"{ns.split('.')[1]}, {dist_:.0f} km", transform=a.transAxes, fontsize=13, fontweight="bold", color=INK)
    a.text(1.0, 1.03, f"SNR {snr:.0f} dB", transform=a.transAxes, fontsize=12, color=INK, ha="right")
    a.set_ylabel("µm/s", fontsize=11)
    if k == 1: a.set_xlabel("seconds from event time", fontsize=11.5)
    else: a.text(-65, -lim * 0.85, "noise window", ha="center", fontsize=10.5, color=MUTED); a.text(20, -lim * 0.85, "event window", ha="center", fontsize=10.5, color=CM)
fig.text(0.72, 0.7, "How A is measured", fontsize=14, fontweight="bold", color=INK, va="top")
fig.text(0.72, 0.65, "1  vertical channel, in m/s\n2  band-pass 1–20 Hz\n3  largest swing in the event\n    window (−20 to +60 s)", fontsize=12, color=INK2, va="top", linespacing=1.5)
fig.text(0.72, 0.43, "Kept if SNR ≥ 6 dB", fontsize=14, fontweight="bold", color=INK, va="top")
fig.text(0.72, 0.38, "SNR = loudest 2 s in the event\nwindow ÷ typical 2 s of noise\n(≥ 10 dB for the calibration)", fontsize=12, color=INK2, va="top", linespacing=1.5)
foot(fig, "Example: the surface event of 2021-03-06 12:00:35 UTC. Code: src/retrain/event_net.py (qxn_event); table /data/wsd01/ak287/trends/amps.parquet.")
fig.savefig(f"{OUT}/a2_amplitude.png"); plt.close(fig)

# ---------------- a3: R ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Term R: the distance", "Straight-line distance from the event to each station; the event position comes from its location")
a = fig.add_axes([0.06, 0.15, 0.4, 0.6])
ex, ey = kx(EV["lat"], EV["lon"])
for ns in ["UW.STAR", "UW.RCM", "UW.RCS", "UW.RER"]:
    sx, sy = kx(*STATIONS[ns][:2]); isn = ns in set(near.station)
    a.plot([ex, sx], [ey, sy], color=CL if isn else "#d9d8d2", lw=2 if isn else 1, zorder=1)
    a.plot(sx, sy, "^", ms=12, color=INK if isn else MUTED, mec="white", zorder=3)
    Rv = e.set_index("station").R.get(ns)
    a.text(sx + 0.25, sy + 0.25, f"{ns.split('.')[1]}" + (f"\nR = {Rv:.1f} km" if isn else ""), fontsize=10.5, color=INK if isn else MUTED, fontweight="bold" if isn else "normal")
a.plot(ex, ey, "*", ms=20, color=CL, mec="white", zorder=4); a.text(ex - 0.3, ey - 0.7, "event", fontsize=11, color=CL, ha="right", fontweight="bold")
a.plot(0, 0, marker=(5, 1, 0), ms=11, color=AMB); a.text(0.3, 0.3, "summit", fontsize=10, color=AMB)
a.set_aspect("equal"); a.set_xlim(-7, 5); a.set_ylim(-7, 3); a.set_xlabel("km east of summit", fontsize=11); a.set_ylabel("km north", fontsize=11); a.tick_params(labelsize=10)
fig.text(0.53, 0.72, "Depth", fontsize=14, fontweight="bold", color=INK, va="top")
fig.text(0.53, 0.675, "earthquakes: ComCat depth\nsurface events: 1 km below the station\n(R never below 1 km)", fontsize=12, color=INK2, va="top", linespacing=1.45)
b = fig.add_axes([0.55, 0.17, 0.4, 0.26])
fig.text(0.53, 0.5, "Where the event position comes from", fontsize=14, fontweight="bold", color=INK, va="top")
cat = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["mag_loc_basis"])
vc = cat.mag_loc_basis.value_counts(normalize=True)
labs = [("ComCat", "ComCat (earthquakes)"), ("catalog", "our location"), ("summit assumed", "no location: summit")]
for k2, (key, lab) in enumerate(labs):
    v = vc.get(key, 0); b.barh(2 - k2, v, color=[CF, CL, MUTED][k2], height=0.6); b.text(v + 0.01, 2 - k2, f"{v:.1%}", va="center", fontsize=12, fontweight="bold")
b.set_yticks([2, 1, 0]); b.set_yticklabels([l for _, l in labs], fontsize=11.5); b.set_xlim(0, 0.85); b.set_xticks([]); b.spines["bottom"].set_visible(False)
foot(fig, "Example event of 2021-03-06 at its catalog location. src/magnitude/magnitude.py (load); final catalog column mag_loc_basis.")
fig.savefig(f"{OUT}/a3_distance.png"); plt.close(fig)

# ---------------- a4: c ----------------
c = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv")
qs = sorted(c.quarter.unique()); lo = c[c.station == "UW.LO2"].set_index("quarter").c
lo = pd.Series(lo.reindex(qs).to_numpy()).interpolate(method="nearest").ffill().bfill().set_axis(qs)
c["cn"] = c.c - c.quarter.map(lo - lo.mean()); c["t"] = c.quarter.str[:4].astype(int) + (c.quarter.str[-1].astype(int) - 1) / 4
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Term c: how much each station over- or under-reads", "Found every quarter by comparing stations on the same events (all 1.5 million events, no magnitudes needed)")
steps = ["Event level = middle reading\nof the stations that heard it\n(a yardstick, not the magnitude)",
         "Station c = middle of\n(its reading − event level)\nover the quarter's events",
         "Redo the event levels with\nc removed; repeat 6× until\nnothing changes (< 0.01)",
         "Shift every c so LO2 stays\nat its usual level"]
for k, t1 in enumerate(steps):
    y0 = 0.62 - k * 0.135; box(fig, 0.04, y0, 0.235, 0.105, TINT)
    fig.text(0.05, y0 + 0.052, f"{k + 1}", fontsize=18, fontweight="bold", color=AMB, va="center")
    fig.text(0.075, y0 + 0.052, t1, fontsize=10.5, color=INK, va="center", linespacing=1.3)
    if k < 3: arrow(fig, (0.155, y0), (0.155, y0 - 0.03))
fig.patches.append(FancyArrowPatch((0.282, 0.43), (0.282, 0.67), transform=fig.transFigure, connectionstyle="arc3,rad=0.35", arrowstyle="-|>", mutation_scale=16, lw=1.5, color=MUTED))
a = fig.add_axes([0.37, 0.17, 0.58, 0.55])
for st_, col, lab in [("UW.FMW", AMB, "FMW"), ("UW.LON", PUR, "LON"), ("UW.STAR", BAD, "STAR"), ("UW.LO2", INK, "LO2 (pinned)")]:
    x = c[c.station == st_].sort_values("t"); y = x.cn - x.cn.median()
    a.plot(x.t, y, color=col, lw=3 if st_ == "UW.LO2" else 1.8, marker="o", ms=2.5); a.text(2025.9, y.iloc[-1] + {"STAR": 0.1, "LO2 (pinned)": -0.1}.get(lab, 0), lab, color=col, fontsize=11, fontweight="bold", va="center")
a.axhline(0, color=MUTED, lw=1); a.set_ylim(-0.8, 2.2); a.set_xlim(2009.7, 2027.6); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_ylabel("station c, above its usual value (log₁₀)", fontsize=11); a.tick_params(labelsize=10.5)
a.annotate("FMW upgraded: reads ~3× higher", (2021, 0.53), (2012.5, 1.25), fontsize=10.5, color=AMB, arrowprops=dict(arrowstyle="-|>", color=AMB, lw=1.2))
a.annotate("LON channel change: ~2× higher", (2019.5, 0.32), (2012.5, 0.85), fontsize=10.5, color=PUR, arrowprops=dict(arrowstyle="-|>", color=PUR, lw=1.2))
a.annotate("STAR reads ×100 for one quarter", (2024.0, 2.0), (2016.3, 1.85), fontsize=10.5, color=BAD, va="center", arrowprops=dict(arrowstyle="-|>", color=BAD, lw=1.2))
a.text(2010, -0.72, "+1 = the station reads 10× too high that quarter; flat = instrument unchanged", fontsize=10, color=INK2)
foot(fig, "\"Middle\" = median, so one glitching station cannot pull it. Clear readings only (SNR ≥ 10 dB). src/trends/sizes.py (solve); LO2 pin in src/magnitude/magnitude.py.")
fig.savefig(f"{OUT}/a4_gain.png"); plt.close(fig)

# ---------------- a5: site (and the fit result) ----------------
med_c = c.groupby("station").cn.median()
tot = pd.Series({s: coef["site"][s] + med_c.get(s, 0) for s in coef["site"]}); tot = tot - tot["UW.LO2"]
tot = tot.sort_values()
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Terms α, β, γ and site: the earthquake fit", f"One least-squares fit on {7129:,} PNSN/USGS earthquakes (83,303 readings) gives all of them at once")
nums = [("α", f"{al:.2f}", f"1 magnitude = ×{10 ** al:.1f} amplitude"), ("β", f"{be:.2f}", f"2× distance = ÷{2 ** be:.2f} amplitude"),
        ("γ", f"{ga:+.4f}", "extra loss per km: negligible")]
for k, (sym, val, mean) in enumerate(nums):
    y0 = 0.6 - k * 0.15; box(fig, 0.04, y0, 0.3, 0.12, TINT)
    fig.text(0.055, y0 + 0.06, sym, fontsize=26, fontweight="bold", color=CF, va="center")
    fig.text(0.1, y0 + 0.08, val, fontsize=18, fontweight="bold", color=INK, va="center")
    fig.text(0.1, y0 + 0.035, mean, fontsize=11.5, color=INK2, va="center")
fig.text(0.04, 0.22, "Summary of the fit; how each number\nwas found is on the slides before", fontsize=11.5, color=INK2, va="top", linespacing=1.4)
a = fig.add_axes([0.47, 0.13, 0.48, 0.6])
fig.text(0.42, 0.77, "site: how loud each station reads at the same distance", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
fig.text(0.42, 0.74, "relative to LO2 (gain at its usual level)", fontsize=11, color=INK2, va="bottom")
yy = np.arange(len(tot))
a.barh(yy, tot.values, color=[INK if s == "UW.LO2" else (CF if v > 0 else "#f2c4a8") for s, v in tot.items()], height=0.7)
a.set_yticks(yy); a.set_yticklabels([s.split(".")[1] for s in tot.index], fontsize=9.5); a.axvline(0, color=INK, lw=1)
xt = [-1, -0.5, 0, 0.5, 1]; a.set_xticks(xt); a.set_xticklabels([f"×{10 ** v:.2g}" for v in xt], fontsize=10); a.set_xlim(min(-1.05, tot.min() - 0.05), max(1.05, tot.max() + 0.05))
a.set_xlabel("amplitude compared with LO2", fontsize=11)
foot(fig, "Fit: log₁₀A − c = α M − β log₁₀R − γR + site (amplitude direction, each quake weighted once). /data/wsd01/ak287/magnitude/coefs.json")
fig.savefig(f"{OUT}/a5_fit.png"); plt.close(fig)

# ---------------- a6: final equation ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The final equation", "All terms filled in")
fig.canvas.draw()
parts = [("M = ( ", INK), ("log₁₀A", CM), (" − ", INK), ("c", CG), (" − ", INK), ("site", CF), (" + ", INK), (f"{be:.2f}", CF), ("·", INK),
         ("log₁₀R", CL), (" − ", INK), (f"{abs(ga):.4f}", CF), ("·", INK), ("R", CL), (" ) / ", INK), (f"{al:.2f}", CF)]
r = fig.canvas.get_renderer(); tmp = [fig.text(0, 0, t, fontsize=30, fontweight="bold") for t, _ in parts]
w = sum(t.get_window_extent(r).width for t in tmp) / fig.bbox.width
for t in tmp: t.remove()
fs = 30 * min(1, 0.9 / w); put(fig, 0.5 - w * fs / 30 / 2, 0.66, parts, fs)
box(fig, 0.2, 0.36, 0.6, 0.16, "#eaf1fb")
fig.text(0.5, 0.465, "event M  =  middle (median) of the 3 nearest stations' M", fontsize=19, fontweight="bold", color=INK, ha="center", va="center")
fig.text(0.5, 0.4, "only stations with SNR ≥ 6 dB", fontsize=13, color=INK2, ha="center", va="center")
for k, (big, small) in enumerate([(f"×{10 ** al:.1f}", "amplitude = +1 magnitude"), (f"÷{2 ** be:.2f}", "amplitude per doubling of distance"), ("±0.29", "typical uncertainty (later slides)")]):
    x0 = 0.12 + k * 0.27; fig.text(x0 + 0.1, 0.24, big, fontsize=24, fontweight="bold", color=INK, ha="center")
    fig.text(x0 + 0.1, 0.19, small, fontsize=11.5, color=INK2, ha="center")
foot(fig, "src/magnitude/magnitude.py (station_mag, apply). Final catalog columns M, M_unc, n_mag.")
fig.savefig(f"{OUT}/a6_final.png"); plt.close(fig)

# ---------------- a7: worked example (table) ----------------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Worked example: one surface event", "2021-03-06 12:00:35 UTC, the same event as the location slides; heard by 20 stations, 3 nearest used")
cols = [("station", INK), ("R (km)", CL), ("log₁₀A", CM), ("− c", CG), ("− site", CF), ("+ 0.97·log₁₀R", CF), ("÷ 0.93  =  M", INK)]
xs = [0.06, 0.18, 0.3, 0.43, 0.55, 0.67, 0.83]
for x, (h_, col) in zip(xs, cols): fig.text(x, 0.72, h_, fontsize=13.5, fontweight="bold", color=col, ha="left")
fig.lines.append(plt.Line2D([0.05, 0.96], [0.705, 0.705], transform=fig.transFigure, color=AX, lw=1))
rows = list(near.itertuples()) + [None] + list(e[e.snr_db >= 6].iloc[3:5].itertuples())
y = 0.64
for r_ in rows:
    if r_ is None:
        fig.text(0.06, y + 0.012, "not used (farther):", fontsize=11, color=MUTED); y -= 0.05; continue
    used = r_.station in set(near.station); col = INK if used else MUTED
    vals = [r_.station.split(".")[1], f"{r_.R:.1f}", f"{r_.la:+.2f}", f"{-r_.c:+.2f}", f"{-r_.site:+.2f}", f"{be * np.log10(r_.R) + ga * r_.R:+.2f}", f"{r_.Mj:+.2f}"]
    for x, v in zip(xs, vals): fig.text(x, y, v, fontsize=14, color=col, fontweight="bold" if (used and x == xs[-1]) else "normal")
    y -= 0.07
box(fig, 0.6, 0.12, 0.36, 0.11, "#eaf1fb")
fig.text(0.62, 0.175, f"middle of {', '.join(f'{v:.2f}' for v in sorted(near.Mj))}", fontsize=13, color=INK2, va="center")
fig.text(0.94, 0.175, f"M = {Mev:.2f}", fontsize=20, fontweight="bold", color=INK, va="center", ha="right")
fig.text(0.06, 0.175, "Each row: add across, then divide by 0.93.\nThe first row: (−6.35 + 0.05 + 6.25 + 0.26) / 0.93 = 0.23", fontsize=12, color=INK2, va="center", linespacing=1.5)
foot(fig, "Values from /data/wsd01/ak287/trends/amps.parquet, station_terms.csv (LO2-pinned) and coefs.json; catalog M for this event = 0.231.")
fig.savefig(f"{OUT}/a7_example.png"); plt.close(fig)

# ---------------- a8: uncertainty sources ----------------
sc = pd.Series(coef["scatter"]).sort_values()
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Uncertainty: two ingredients", "How good the stations usually are, and how much they disagree on this event")
a = fig.add_axes([0.08, 0.17, 0.36, 0.53])
fig.text(0.04, 0.77, "1 · each station's usual miss", fontsize=14, fontweight="bold", color=INK, va="bottom")
fig.text(0.04, 0.74, "spread of (station M − PNSN M) over the earthquakes", fontsize=11, color=INK2, va="bottom")
yy = np.arange(len(sc)); used = set(near.station)
a.barh(yy, sc.values, color=[COL["su"] if s in used else "#c9c8c1" for s in sc.index], height=0.7)
a.set_yticks(yy); a.set_yticklabels([s.split(".")[1] for s in sc.index], fontsize=9.5); a.set_xlabel("magnitude units", fontsize=11); a.tick_params(axis="x", labelsize=10)
for s_ in used: a.text(sc[s_] + 0.02, list(sc.index).index(s_), f"{sc[s_]:.2f}", va="center", fontsize=10, color=COL["su"], fontweight="bold")
b = fig.add_axes([0.58, 0.3, 0.37, 0.4])
fig.text(0.55, 0.77, "2 · how much the 3 nearest disagree", fontsize=14, fontweight="bold", color=INK, va="bottom")
fig.text(0.55, 0.74, "the example event", fontsize=11, color=INK2, va="bottom")
b.scatter(near.Mj, [0, 0, 0], s=160, color=COL["su"], ec="white", zorder=3)
for _, r_ in near.iterrows(): b.text(r_.Mj, 0.25, r_.station.split(".")[1], ha="center", fontsize=11, color=COL["su"], fontweight="bold")
b.axvline(Mev, color=INK, ls="--", lw=1.5); b.set_ylim(-1, 1); b.set_yticks([]); b.spines["left"].set_visible(False); b.set_xlim(-0.2, 0.7)
b.set_xlabel("magnitude from each station", fontsize=11); b.tick_params(labelsize=10)
b.annotate("", (near.Mj.max(), -0.45), (near.Mj.min(), -0.45), arrowprops=dict(arrowstyle="<->", color=AMB, lw=1.8))
b.text(near.Mj.mean(), -0.75, f"spread (std) {near.Mj.std():.2f}", ha="center", fontsize=11.5, color=AMB, fontweight="bold")
fig.text(0.55, 0.13, "uncertainty = √( usual miss² / 3  +  spread² / 3 )", fontsize=15, fontweight="bold", color=INK)
fig.text(0.55, 0.085, "(n = 3 stations; fewer stations → larger)", fontsize=11, color=INK2)
foot(fig, "Usual miss = coefs.json 'scatter' (per-station standard deviation in the calibration). src/magnitude/magnitude.py (apply).")
fig.savefig(f"{OUT}/a8_unc_sources.png"); plt.close(fig)

# ---------------- a9: uncertainty worked example ----------------
s_m = np.mean([coef["scatter"][s] for s in near.station]); sp = near.Mj.std(); v1, v2 = s_m ** 2 / 3, sp ** 2 / 3; U = np.sqrt(v1 + v2)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Uncertainty: worked example", "The same event: STAR, RCM and RCS")
rows = [("usual miss of STAR, RCM, RCS", ", ".join(f"{coef['scatter'][s]:.2f}" for s in near.station), f"mean {s_m:.3f}"),
        ("spread of their magnitudes", ", ".join(f"{v:.2f}" for v in near.Mj), f"std {sp:.3f}"),
        ("usual miss² / 3", f"{s_m:.3f}² / 3", f"{v1:.4f}"), ("spread² / 3", f"{sp:.3f}² / 3", f"{v2:.4f}"),
        ("add, then square root", f"√({v1:.4f} + {v2:.4f})", f"{U:.2f}")]
for k, (l1, l2, l3) in enumerate(rows):
    y0 = 0.68 - k * 0.085
    fig.text(0.06, y0, f"{k + 1}", fontsize=16, fontweight="bold", color=AMB); fig.text(0.09, y0, l1, fontsize=13, color=INK)
    fig.text(0.36, y0, l2, fontsize=13, color=INK2); fig.text(0.62, y0, l3, fontsize=14, color=INK, fontweight="bold", ha="right")
b = fig.add_axes([0.68, 0.32, 0.28, 0.38])
b.bar([0, 1], [v1, v2], color=[COL["su"], AMB], width=0.6); b.set_xticks([0, 1]); b.set_xticklabels(["usual miss", "disagreement"], fontsize=11)
b.set_yticks([]); b.spines["left"].set_visible(False); b.set_title("share of the uncertainty²", fontsize=11.5, color=INK2, loc="left")
for x, v in [(0, v1), (1, v2)]: b.text(x, v + 0.001, f"{v / (v1 + v2):.0%}", ha="center", fontsize=12, fontweight="bold")
box(fig, 0.06, 0.12, 0.88, 0.12, "#eaf1fb")
fig.text(0.5, 0.18, f"M = {Mev:.2f} ± {U:.2f}", fontsize=24, fontweight="bold", color=INK, ha="center", va="center")
foot(fig, "Matches the catalog: M 0.231, M_unc 0.222.")
fig.savefig(f"{OUT}/a9_unc_example.png"); plt.close(fig)

# ---------------- a10: does the uncertainty hold up ----------------
cm = pd.read_csv(f"{SD}/cal_M.csv"); zz = (cm.M - cm.M_ref) / cm.M_unc
cov1, cov2 = (zz.abs() <= 1).mean(), (zz.abs() <= 2).mean()
cat = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["M_unc", "n_mag"])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Does the uncertainty hold up?", f"Miss against PNSN divided by our uncertainty, for the {len(cm):,} calibration earthquakes")
a = fig.add_axes([0.07, 0.17, 0.48, 0.53])
a.hist(zz.clip(-4, 4), bins=np.arange(-4, 4.01, 0.25), density=True, color="#f2c4a8", lw=0)
xx = np.linspace(-4, 4, 200); a.plot(xx, np.exp(-xx ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=2)
a.axvspan(-1, 1, color=COL["su"], alpha=0.08, lw=0); a.set_xlabel("(our M − PNSN M) / uncertainty", fontsize=11.5); a.set_yticks([]); a.spines["left"].set_visible(False)
a.text(2.2, 0.36, "black: what a\nperfect ±1σ gives", fontsize=10.5, color=INK)
for k, (lab, v, ideal) in enumerate([("within ±1 uncertainty", cov1, 0.68), ("within ±2 uncertainty", cov2, 0.95)]):
    y0 = 0.62 - k * 0.15; fig.text(0.62, y0, f"{v:.0%}", fontsize=28, fontweight="bold", color=COL["su"], va="center")
    fig.text(0.72, y0 + 0.015, lab, fontsize=12.5, color=INK, va="center"); fig.text(0.72, y0 - 0.025, f"ideal {ideal:.0%}", fontsize=11, color=INK2, va="center")
fig.text(0.62, 0.36, "Catalog", fontsize=13.5, fontweight="bold", color=INK, va="top")
fig.text(0.62, 0.32, f"median uncertainty {cat.M_unc.median():.2f}\n{(cat.n_mag == 3).mean():.0%} of events use 3 stations", fontsize=12, color=INK2, va="top", linespacing=1.5)
fig.text(0.62, 0.2, "Not included: location error, and the\ndistance rule below 3 km (few readings)", fontsize=11.5, color=BAD, va="top", linespacing=1.4)
foot(fig, "In-sample (the same earthquakes the fit used); held-out check of M itself on the next slide.")
fig.savefig(f"{OUT}/a10_unc_check.png"); plt.close(fig)
print("ok", U, cov1, cov2)
