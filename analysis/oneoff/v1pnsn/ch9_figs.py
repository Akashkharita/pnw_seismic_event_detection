import json, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch9_magnitude"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834"}; AMB, BAD, TINT, PUR = "#eda100", "#d03b3b", "#f4f3ee", "#7a5cc7"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="MAGNITUDE"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")
def box(fig, x, y, w, h, c):
    fig.patches.append(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012", transform=fig.transFigure, color=c, lw=0))
def arrow(fig, a, b):
    fig.patches.append(FancyArrowPatch(a, b, transform=fig.transFigure, arrowstyle="-|>", mutation_scale=22, lw=2, color=INK2))
rep = open(f"{R0}/data/magnitude/report.txt").read()
def yearly(tag):
    blk = rep.split(tag, 1)[1].split("\n")[0 if tag.endswith(":") else 1] if False else rep.split(tag, 1)[1]
    return {2000 + int(y): float(v) for y, v in re.findall(r"(\d\d): ([+-]\d\.\d\d)", blk.split("(15-year")[0].split("change over")[0])}
held = {2000 + int(y): (float(m), float(s_), int(n)) for y, m, s_, n in re.findall(r"(\d\d): ([+-]\d\.\d\d) \((\d\.\d\d), (\d+)\)", rep)}
allst = yearly("median over ALL stations with SNR >= 6 dB:"); lo2 = yearly("LO2 alone, same events:")
mc = {2000 + int(y): float(v) for y, v in re.findall(r"(\d\d): ([+-]\d\.\d\d)", rep.split("su magnitude of completeness by year")[1])}
coef = json.load(open("/data/wsd01/ak287/magnitude/coefs.json"))

exec(open('/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_s1.py').read())

# ---------- 2: anchor ----------
c = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv")
p = c[c.station.isin(["UW.FMW", "UW.LON", "UW.LO2"])].pivot(index="quarter", columns="station", values="c")
t = np.array([int(q[:4]) + (int(q[-1]) - 1) / 4 for q in p.index])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A hidden drift: the station-gain anchor", "Each station's gain is tracked quarter by quarter; the old method fixed the scale so that FMW, LON and LO2 average to zero")
a = fig.add_axes([0.07, 0.2, 0.55, 0.55])
for st, col, lab in (("UW.FMW", AMB, "FMW (upgraded 2018)"), ("UW.LON", PUR, "LON (channel change 2019)"), ("UW.LO2", INK, "LO2 (sensor never changed)")):
    a.plot(t, p[st].values, color=col, lw=2.8 if st == "UW.LO2" else 2, marker="o", ms=3.5, label=lab)
a.axhline(0, color=MUTED, lw=1); a.axvspan(2018, 2019.25, color="#fff3d6", lw=0, zorder=0)
a.set_xlabel("year"); a.set_ylabel("gain term, old anchor (log₁₀)"); a.set_ylim(-0.5, 0.35); a.legend(frameon=False, fontsize=10.5, loc="lower left", ncol=3, bbox_to_anchor=(0, 0))
a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.set_title("Old anchor: mean of FMW, LON, LO2 = 0", loc="left", fontsize=13.5, fontweight="bold", color=INK)
o = p["UW.LO2"]; d = o[[q for q in p.index if q >= "2020"]].mean() - o[[q for q in p.index if q < "2017"]].mean()
tt = fig.add_axes([0.67, 0.2, 0.31, 0.55]); tt.axis("off")
tt.text(0, 1.0, "What went wrong", fontsize=15, fontweight="bold", color=INK, va="top")
tt.text(0, 0.9, f"FMW's upgrade raised its term. To keep\nthe three averaging zero, LO2 was\npushed down by {abs(d):.1f} although its sensor\nnever changed, and with it every\nother station's term.\n\n"
        "Effect: events after 2018 looked\nbigger than they were, a drift that\ncould be mistaken for volcanic change.\n\n", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
tt.text(0, 0.27, "Fix: anchor on LO2 alone.", fontsize=14, color=COL["px"], fontweight="bold", va="top")
foot(fig, "Station terms: /data/wsd01/ak287/trends/station_terms.csv (old sizes.py anchor). The new magnitude shifts every quarter so LO2's term stays at its long-term mean.")
fig.savefig(f"{OUT}/2_anchor.png"); plt.close(fig)

# ---------- 3: check ----------
m = pd.read_csv("/data/wsd01/ak287/validate/matches_comcat.csv")
cat = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label", "M", "M_unc", "S", "mag_loc_basis", "t_onset", "local_hour"]).set_index("id")
m = m[(m.dist <= 40) & (m.magType == "ml") & m.cat_id.notna()].copy(); m["M"] = m.cat_id.map(cat.M); m["S"] = m.cat_id.map(cat.S); m = m.dropna(subset=["M"])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Checked against ComCat", "Fit on half the earthquakes, tested on the other half: our magnitude minus ComCat ML, by year")
a = fig.add_axes([0.07, 0.2, 0.55, 0.55]); yrs = sorted(held)
med = np.array([held[y][0] for y in yrs]); sd = np.array([held[y][1] for y in yrs])
a.fill_between(yrs, med - sd, med + sd, color="#e3e2dc", lw=0, label="± 1 standard deviation")
a.plot(yrs, med, color=INK, lw=2.8, marker="o", label="3 nearest stations (used)")
a.plot(sorted(allst), [allst[y] for y in sorted(allst)], color=AMB, lw=1.8, ls=(0, (4, 2)), label="all stations (rejected)")
a.plot(sorted(lo2), [lo2[y] for y in sorted(lo2)], color=PUR, lw=1.8, ls=":", label="LO2 alone (check)")
a.axhline(0, color=MUTED, lw=1); a.set_ylim(-0.5, 0.5); a.set_xlabel("year"); a.set_ylabel("our M − ComCat ML (median)")
a.legend(frameon=False, fontsize=11, loc="lower left", ncol=2); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_title("Held-out earthquakes (fit on even, test on odd)", loc="left", fontsize=13.5, fontweight="bold", color=INK)
b = fig.add_axes([0.71, 0.2, 0.26, 0.55]); b.scatter(m.mag, m.M, s=5, color=COL["eq"], alpha=0.25, lw=0)
b.plot([-1, 4], [-1, 4], color=INK, lw=1.2); b.set_xlim(-1, 3.5); b.set_ylim(-1, 3.5); b.set_aspect("equal")
r = np.corrcoef(m.mag, m.M)[0, 1]; b.text(-0.8, 3.1, f"r = {r:.2f}\nn = {len(m):,}", fontsize=11.5, color=INK)
b.set_xlabel("ComCat ML"); b.set_ylabel("catalog M"); b.grid(color=GRID); b.set_axisbelow(True)
b.set_title("Catalog vs ComCat", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.1, f"No drift over 15 years (−0.02 change; on average ~0.06 above ComCat), scatter ~0.25. The all-station median dips in 2021 when\n"
         "stations were added; the 3 nearest do not. A small bump in 2019–20 (+0.15) is left as is.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "Held-out numbers: data/magnitude/report.txt. Scatter: ComCat ML within 40 km matched to catalog events (fit used half of them).")
fig.savefig(f"{OUT}/3_check.png"); plt.close(fig)

# ---------- 4: catalog ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Magnitudes in the catalog", f"{cat.M.notna().mean():.1%} of {len(cat):,} events have a magnitude; median uncertainty {cat.M_unc.median():.2f}")
a = fig.add_axes([0.07, 0.2, 0.5, 0.55]); bins = np.arange(-2, 3.01, 0.1)
for l in ["su", "eq", "px"]:
    v = cat.M[cat.label == l].dropna(); h, _ = np.histogram(v, bins)
    a.step(bins[:-1], h / h.max(), where="post", color=COL[l], lw=2.4, label=f"{dict(su='surface events', eq='earthquakes', px='explosions')[l]}: median {v.median():+.2f} (n = {len(v):,})")
a.set_xlabel("magnitude"); a.set_ylabel("events (scaled to peak)"); a.legend(frameon=False, fontsize=10.5, loc="upper left"); a.set_xlim(-2, 3); a.set_ylim(0, 1.45); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
a.set_title("Size of each class", loc="left", fontsize=13.5, fontweight="bold", color=INK)
b = fig.add_axes([0.66, 0.2, 0.31, 0.55]); ys = sorted(mc)
b.plot(ys, [mc[y] for y in ys], color=COL["su"], lw=2.6, marker="o"); b.set_ylim(-0.6, 0.2); b.set_xlabel("year"); b.set_ylabel("completeness magnitude")
b.grid(axis="y", color=GRID); b.set_axisbelow(True); b.set_title("Surface events: complete above", loc="left", fontsize=13.5, fontweight="bold", color=INK)
fig.text(0.04, 0.1, "Explosions are the biggest (blasts heard across the network); surface events are mostly below M 0. Earthquake sizes are biased low:\n96% have no location and use the summit distance (see limits). "
         "Surface events are complete to M −0.05 or lower every year.", fontsize=12.5, color=INK, va="top", linespacing=1.45)
foot(fig, "Completeness: maximum curvature + 0.2 per year (data/magnitude/report.txt). Final catalog column M.")
fig.savefig(f"{OUT}/4_catalog.png"); plt.close(fig)

# ---------- 5: old vs new ----------
mm = m.dropna(subset=["S"]); old = 4.13 + 0.50 * mm.S
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Old size vs new magnitude", "Same ComCat earthquakes (ML, within 40 km). A good magnitude follows the 1:1 line")
for k, (vals, ttl, col) in enumerate(((old, "old: M = 4.13 + 0.50 S", MUTED), (mm.M, "new: distance-corrected, 3 nearest", COL["eq"]))):
    a = fig.add_axes([0.07 + k * 0.33, 0.18, 0.27, 0.58]); a.scatter(mm.mag, vals, s=5, color=col, alpha=0.25, lw=0)
    a.plot([-1, 4], [-1, 4], color=INK, lw=1.2); sl = np.polyfit(mm.mag, vals, 1)[0]
    a.set_xlim(-1, 3.5); a.set_ylim(-1, 3.5); a.set_aspect("equal"); a.grid(color=GRID); a.set_axisbelow(True)
    a.set_xlabel("ComCat ML"); a.set_ylabel("catalog value"); a.set_title(ttl, loc="left", fontsize=13, fontweight="bold", color=INK)
    rr = np.corrcoef(mm.mag, vals)[0, 1]; a.text(-0.8, 3.1, f"slope {sl:.2f}\nr = {rr:.2f}", fontsize=12, color=INK)
t_ = fig.add_axes([0.74, 0.18, 0.24, 0.58]); t_.axis("off")
t_.text(0, 1.0, "What changed", fontsize=15, fontweight="bold", color=INK, va="top")
t_.text(0, 0.9, "• The old size mixed near and far\n  stations, and its fit (M on S)\n  shrank the range: small events\n  too big, big ones too small.\n\n• The new one corrects distance,\n  uses the 3 nearest stations, the\n  LO2 anchor, and is fitted in the\n  amplitude direction.", fontsize=12.5, color=INK2, va="top", linespacing=1.45)
foot(fig, "Old size S: catalog column S (sizes.py); 4.13 + 0.50 S was its earlier ComCat fit. New: column M.")
fig.savefig(f"{OUT}/5_old_new.png"); plt.close(fig)

# ---------- 6: limits ----------
sc = pd.Series(coef["scatter"]).sort_values(ascending=False)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What to keep in mind", "Three limits of the magnitudes")
bx = [("No location: assume the summit", f"{(cat.mag_loc_basis == 'summit assumed').mean():.0%} of events have no location,\nso distance is taken from the\nsummit (96% of earthquakes).\nAn earthquake 20 km away then\nlooks closer than it is, and its\nmagnitude comes out too small."),
      ("Some stations are noisy", f"Per-station scatter against\nComCat: {sc.min():.2f} to {sc.max():.2f} magnitude\nunits ({sc.index[0].split('.')[1]} {sc.iloc[0]:.2f}, {sc.index[1].split('.')[1]} {sc.iloc[1]:.2f},\n{sc.index[2].split('.')[1]} {sc.iloc[2]:.2f}). The median of the 3\nnearest damps one bad station,\nnot two."),
      ("A small 2019–20 bump", "Against held-out ComCat, 2019\nand 2020 sit +0.16 and +0.13\nhigh; every other year within\n±0.11. Left uncorrected: small,\nand its cause is not found.")]
for k, (t1, body) in enumerate(bx):
    x0 = 0.04 + k * 0.315; box(fig, x0, 0.33, 0.29, 0.45, TINT)
    fig.text(x0 + 0.018, 0.75, t1, fontsize=14.5, fontweight="bold", color=INK, va="top"); fig.text(x0 + 0.018, 0.67, body, fontsize=12.5, color=INK2, va="top", linespacing=1.5)
foot(fig, "data/magnitude/report.txt; /data/wsd01/ak287/magnitude/coefs.json (scatter); final catalog column mag_loc_basis.")
fig.savefig(f"{OUT}/6_limits.png"); plt.close(fig)
print("ok", len(m), r)
