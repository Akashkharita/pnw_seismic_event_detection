import sys, os
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from matplotlib.colors import LogNorm
from pick_summit import STATIONS, SUMMIT
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/ch8_location"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, AMB, BAD, TINT, GOOD = "#2a78d6", "#eda100", "#d03b3b", "#f4f3ee", "#1baf7a"
MC = {"onset_median": INK, "enveloc": "#7a5cc7", "a4": SU, "env_onset": "#2f8f8f", "amp_max_snr2": "#c47a12", "summit": MUTED}
MN = {"onset_median": "catalog location (median)", "enveloc": "ENVELOC", "a4": "a4 picker onsets", "env_onset": "envelope onsets", "amp_max_snr2": "AmpLoc, gated", "summit": "'it was at the summit'"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="LOCATION"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def arrow(fig, a, b):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2, color=INK2))
pc = lambda v, d=0: f"{100 * v:.{d}f}%"
coslat = np.cos(np.radians(SUMMIT[0]))
c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["label", "lat", "lon", "u90_km", "loc_n_methods", "n_det", "d_summit_km"])
c["located"] = c.lat.notna(); s = c[c.label == "su"]; L = c[c.located]
R = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_errors.csv")

nm = L.loc_n_methods.value_counts().sort_index()
exec(open('/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch8_s1.py').read())

# ---------- 2: coverage ----------
bins = [2, 3, 4, 5, 6, 8, 10, 40]; labs = ["3", "4", "5", "6", "7–8", "9–10", "> 10"]
g = pd.cut(s.n_det, bins); share = s.groupby(g, observed=False).located.mean().values; frac = g.value_counts(normalize=True).sort_index().values
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How many surface events get a location", "Share of catalog surface events with a location, and why the rest have none")
a = fig.add_axes([0.07, 0.2, 0.26, 0.55]); vals = [0.16, s.located.mean()]
a.bar([0, 1], vals, 0.6, color=[MUTED, SU])
for x, v in zip([0, 1], vals): a.text(x, v + 0.015, pc(v), ha="center", fontsize=15, fontweight="bold")
a.set_xticks([0, 1], ["first catalog\n(ENVELOC only)", "final catalog\n(median of 3)"], fontsize=11.5); a.set_ylim(0, 0.6); a.yaxis.set_major_formatter(lambda q, _: pc(q))
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("Surface events located", loc="left", fontsize=13.5, fontweight="bold", color=INK)
b = fig.add_axes([0.42, 0.2, 0.55, 0.55]); x = np.arange(len(labs))
b.bar(x, frac, 0.75, color="#e3e2dc", label="share of surface events with this many stations")
b.plot(x, share, color=SU, lw=2.8, marker="o", ms=8, label="share of them located")
for xx, v in zip(x, share): b.text(xx, v + 0.03, pc(v), ha="center", fontsize=11.5, color=SU, fontweight="bold")
for xx, v in zip(x, frac): b.text(xx, v / 2, pc(v), ha="center", fontsize=10.5, color=INK2)
b.set_xticks(x, labs); b.set_xlabel("stations that detect the event"); b.set_ylim(0, 1.08); b.yaxis.set_major_formatter(lambda q, _: pc(q))
b.legend(frameon=False, fontsize=11.5, loc="upper left"); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.set_title("Location needs stations", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.1, f"{pc(frac[0])} of surface events are seen by only 3 stations; with 9 or more stations almost all are located. Explosions: {pc(c.located[c.label == 'px'].mean())} located.",
         fontsize=12.5, color=INK, va="top")
foot(fig, "First catalog: share of v1 surface events with an ENVELOC location (earlier chapter). Final catalog: /data/wsd01/ak287/final/catalog.parquet.")
fig.savefig(f"{OUT}/2_coverage.png"); plt.close(fig)

# ---------- 3: accuracy ----------
su = R[R.cls == "su"]
summ = su[su.method == "onset_median"][["evid", "d_summit_km"]].drop_duplicates().dropna()
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How close are the locations?", "PNSN surface events with a real source location (not placed on a station), ≤ 15 km from the summit")
a = fig.add_axes([0.07, 0.2, 0.5, 0.55]); xs = np.linspace(0, 10, 201)
for m in ["onset_median", "enveloc", "a4", "env_onset", "amp_max_snr2", "summit"]:
    e = summ.d_summit_km.to_numpy() if m == "summit" else su[su.method == m].err_km.dropna().to_numpy()
    a.plot(xs, [(e <= q).mean() for q in xs], color=MC[m], lw=3 if m == "onset_median" else 1.9, ls=(0, (4, 3)) if m == "summit" else "-",
           label=f"{MN[m]}: median {np.median(e):.1f} km (n = {len(e)})")
a.set_xlabel("location error (km)"); a.set_ylabel("share of events within that error"); a.yaxis.set_major_formatter(lambda q, _: pc(q)); a.set_xlim(0, 10); a.set_ylim(0, 1)
a.grid(color=GRID); a.set_axisbelow(True); a.legend(frameon=False, fontsize=10.5, loc="lower right")
om = su[su.method == "onset_median"].copy(); om["nst"] = om.evid.map(su[su.method == "enveloc"].drop_duplicates("evid").set_index("evid").n_sta)
nb = pd.cut(om.nst, [2, 6, 8, 10, 40], labels=["3–6", "7–8", "9–10", "> 10"])
b = fig.add_axes([0.66, 0.2, 0.31, 0.55]); gg = om.groupby(nb, observed=False).err_km
b.bar(range(4), gg.median().values, 0.6, color=INK)
for k, (v, n) in enumerate(zip(gg.median().values, gg.size().values)): b.text(k, v + 0.05, f"{v:.1f} km\nn = {n}", ha="center", fontsize=10.5)
b.set_xticks(range(4), ["3–6", "7–8", "9–10", "> 10"]); b.set_xlabel("stations with data"); b.set_ylabel("median error (km)"); b.set_ylim(0, 3.3)
b.grid(axis="y", color=GRID); b.set_axisbelow(True); b.set_title("Catalog location, by stations", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.1, "Half the catalog locations are within ~1.9 km of PNSN's. The dashed line is a warning: guessing 'the summit' every time is already 2.5 km,\n"
         "because these reference events cluster near the summit (see limits).", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "Errors: /data/wsd01/ak287/locate/uncert/ref_errors.csv (class su = PNSN su > 0.1 km from every station). n differs by method: each counts the events it located.")
fig.savefig(f"{OUT}/3_accuracy.png"); plt.close(fig)

# ---------- 4: pinned ----------
P = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_pnsn.csv")
idsu = set(R[(R.method == "onset_median") & (R.cls == "su")].evid.astype(str)); idpn = set(R[(R.method == "onset_median") & (R.cls == "su_pinned")].evid.astype(str))
P["evid"] = P.evid.astype(str); Pr = P[P.evid.isin(idsu)].drop_duplicates("evid"); Pp = P[P.evid.isin(idpn)].drop_duplicates("evid")
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Most PNSN surface-event 'locations' sit on a station", "PNSN surface events ≤ 15 km from the summit. A location exactly on a station is a placeholder, not a source")
a = fig.add_axes([0.05, 0.1, 0.45, 0.68]); a.set_aspect(1 / coslat)
for st_, (la, lo, _) in STATIONS.items():
    a.plot(lo, la, "^", ms=9, mfc="white", mec=INK2, mew=1.2, zorder=2)
a.scatter(Pr.lon, Pr.lat, s=18, color=SU, alpha=0.8, zorder=3, label=f"real source location ({len(Pr)})")
cnt = Pp.groupby([Pp.lat.round(3), Pp.lon.round(3)]).size().reset_index(name="n")
a.scatter(cnt.lon, cnt.lat, s=np.clip(cnt.n, 1, 2000) * 0.6 + 20, facecolor="none", edgecolor=BAD, lw=2, zorder=4, label=f"placed on a station ({len(Pp):,})")
OFF = {"STAR": (-0.035, 0.0, "right"), "RCS": (0.03, 0.012, "left"), "RCM": (0.03, -0.012, "left"), "OBSR": (0.0, 0.016, "center")}
for _, r_ in cnt.nlargest(4, "n").iterrows():
    nmst = min(STATIONS, key=lambda k: (STATIONS[k][0] - r_.lat) ** 2 + ((STATIONS[k][1] - r_.lon) * coslat) ** 2).split(".")[1]
    dx, dy, ha = OFF.get(nmst, (0.03, 0.0, "left"))
    a.text(r_.lon + dx, r_.lat + dy, f"{nmst}: {int(r_.n):,}", fontsize=11.5, color=BAD, fontweight="bold", ha=ha, va="center",
           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
a.plot(*SUMMIT[::-1], "*", ms=16, color=INK, zorder=5)
a.set_xlim(SUMMIT[1] - 0.2, SUMMIT[1] + 0.2); a.set_ylim(SUMMIT[0] - 0.13, SUMMIT[0] + 0.13); a.set_xticks([]); a.set_yticks([])
[sp.set_visible(False) for sp in a.spines.values()]; a.legend(frameon=False, fontsize=11.5, loc="upper left")
t = fig.add_axes([0.55, 0.1, 0.42, 0.68]); t.axis("off")
t.text(0, 1.0, "Why it matters", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, f"{pc(len(Pp) / (len(Pp) + len(Pr)))} of these PNSN surface events are placed\nexactly on a station (often the one that\nrecorded them best). Scoring against those\nmeasures distance to a station, not error.\n\n"
       f"Our first accuracy numbers used them. The\nrecalibrated test keeps only the {len(Pr)} with a\nreal location: catalog location 2.6 → 1.9 km\nmedian error, and the 90% radius was rescaled.",
       fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Reference: PNSN su matched to the catalog; 'on a station' = within 0.1 km of a station. /data/wsd01/ak287/locate/uncert/ref_pnsn.csv, report.txt.")
fig.savefig(f"{OUT}/4_pinned.png"); plt.close(fig)

# ---------- 5: uncertainty ----------
om = om.dropna(subset=["u90_km"])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A 90% radius for every location", "Drop stations at random (bootstrap) and re-locate; the spread gives a radius. Then check it against the real errors")
a = fig.add_axes([0.07, 0.2, 0.4, 0.55])
a.scatter(om.u90_km, om.err_km, s=22, color=INK, alpha=0.6)
xx = np.array([0.2, 20]); a.plot(xx, xx, color=MUTED, lw=1.5, ls=(0, (4, 3))); a.plot(xx, 1.75 * xx, color=SU, lw=2.2)
cov0 = (om.err_km <= om.u90_km).mean(); cov1 = (om.err_km <= 1.75 * om.u90_km).mean()
a.text(9, 6.5, f"bootstrap radius:\n{pc(cov0)} inside", fontsize=11, color=MUTED); a.text(1.1, 9, f"× 1.75:\n{pc(cov1)} inside", fontsize=11, color=SU, fontweight="bold")
a.set_xscale("log"); a.set_yscale("log"); a.set_xlim(0.2, 20); a.set_ylim(0.1, 20); a.set_xlabel("bootstrap 90% radius (km)"); a.set_ylabel("real error (km)")
a.grid(color=GRID, which="major"); a.set_axisbelow(True); a.set_title("Reference events: radius vs real error", loc="left", fontsize=13.5, fontweight="bold", color=INK)
b = fig.add_axes([0.57, 0.2, 0.38, 0.55]); u = s.u90_km.dropna()
nn, ee, pp = b.hist(u.clip(upper=15), bins=np.arange(0, 15.5, 0.5), color=SU); pp[0].set_color(BAD); pp[-1].set_color(MUTED)
b.text(0.7, nn[0] * 0.97, f"{pc((u < 0.5).mean())} under 0.5 km: almost\nall 4-station locations, where\nthe bootstrap cannot drop\na station", fontsize=10.5, color=BAD, va="top")
b.text(14.6, nn[-1] * 1.03, f"{pc((u >= 15).mean())} ≥ 15 km", fontsize=10.5, color=INK2, ha="right", va="bottom")
b.axvline(u.median(), color=INK, lw=1.6, ls=(0, (4, 3))); b.text(u.median() + 0.3, b.get_ylim()[1] * 0.55, f"median {u.median():.1f} km", fontsize=12, color=INK)
b.set_xlabel("90% radius (km)"); b.set_ylabel("located surface events"); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.yaxis.set_major_formatter(lambda q, _: f"{q / 1000:.0f}k"); b.set_title("Catalog surface events", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.1, "Raw bootstrap radii are too small; × 1.75 holds 89% of the real errors. But the reference events are well recorded (median 8 stations):\n"
         "for the many 4-station catalog locations the radius is not meaningful and should be read as 'unknown'.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, f"Calibration on {len(om)} PNSN surface events with a real location (catalog location). src/locate/uncert.py; catalog column u90_km.")
fig.savefig(f"{OUT}/5_uncertainty.png"); plt.close(fig)

# ---------- 6: limits ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What the location test cannot tell us", "Three honest limits")
bx = [("References sit near the summit", "Guessing 'the summit' for every event is\nalready 2.5 km from PNSN; our median is\n1.9 km. On 22 ESEC landslides ENVELOC\nis 1.7 km but the summit guess 1.3 km.\n\nThe references are too clustered to\nshow how well we do away from the summit."),
      ("Explosions cannot be tested", f"PNSN blasts are at quarries a median\n~70 km from the summit, outside our\ngrid and network, so every method is\ntens of km off ({R[(R.cls == 'px') & (R.method == 'onset_median')].err_km.median():.0f} km median).\n\nThe locations are built for events on\nand around the volcano."),
      ("Tuning ENVELOC did not help", "Wave speed 1–4 km/s, terrain, a finer\ngrid and longer windows: the best\nsetting gained 0.1 km on held-out days,\nnot significant on ESEC.\n\nProduction settings kept; slower\nspeeds were clearly worse.")]
for k, (t1, body) in enumerate(bx):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.22, 0.29, 0.56, TINT)
    fig.text(x0 + 0.018, 0.75, t1, fontsize=14.5, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.5)
foot(fig, "Sources: /data/wsd01/ak287/locate/uncert/report.txt; ENVELOC settings test src/locate/enveloc_tune.py (179 PNSN su, day-split held out, + 22 ESEC).")
fig.savefig(f"{OUT}/6_limits.png"); plt.close(fig)

# ---------- 7: map ----------
S = s[s.located]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Where the surface events are", f"{len(S):,} located surface events, 2010–25. Colour = number of events per cell (log scale)")
a = fig.add_axes([0.05, 0.08, 0.55, 0.74]); a.set_aspect(1 / coslat)
hb = a.hexbin(S.lon, S.lat, gridsize=90, extent=(SUMMIT[1] - 0.3, SUMMIT[1] + 0.3, SUMMIT[0] - 0.2, SUMMIT[0] + 0.2), bins="log", cmap="Blues", mincnt=1, linewidths=0)
for st_, (la, lo, _) in STATIONS.items(): a.plot(lo, la, "^", ms=7, mfc="white", mec=INK, mew=1)
a.plot(*SUMMIT[::-1], "*", ms=16, color=AMB, mec=INK, zorder=5)
x0_, y0_ = SUMMIT[1] - 0.28, SUMMIT[0] - 0.18; dl = 10 / (111.2 * coslat); a.plot([x0_, x0_ + dl], [y0_, y0_], color=INK, lw=2.5); a.text(x0_ + dl / 2, y0_ + 0.008, "10 km", ha="center", fontsize=11)
a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
cb = fig.colorbar(hb, ax=a, fraction=0.03, pad=0.01); cb.set_label("events per cell", fontsize=11); cb.ax.tick_params(labelsize=9)
t = fig.add_axes([0.66, 0.1, 0.32, 0.7]); t.axis("off")
d = S.d_summit_km
t.text(0, 1.0, "In numbers", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, f"• {pc((d <= 5).mean())} within 5 km of the summit,\n  {pc((d <= 10).mean())} within 10 km.\n\n• Read it on the scale of a few km:\n  half the 90% radii are above 3 km,\n  and 4-station radii are unreliable.\n\n• The faint haze over the whole grid\n  is weakly constrained locations.\n\n• Located events are the better-\n  recorded half; weak 3-station\n  events are missing from the map.",
       fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Triangles: UW/CC stations within 22 km; star: summit. Final catalog, label su with a location.")
fig.savefig(f"{OUT}/7_map.png"); plt.close(fig)
print("ok")
