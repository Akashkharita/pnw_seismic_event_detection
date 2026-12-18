# AmpLoc how-it-works slide on one real reference event with a median AmpLoc error (same refit as dashboard/book/src/amploc_data.py).
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
R0 = "/home/ak287/pnw_seismic_event_detection"; sys.path.insert(0, f"{R0}/src/locate")
import amploc_fast as A
OUT = f"{R0}/dashboard/book/figures/ch1_intro"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, AMB, BAD, OKC = "#2a78d6", "#eda100", "#d03b3b", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="LOCATION"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")

L, U = "/data/wsd01/ak287/locate/days", "/data/wsd01/ak287/locate/uncert"
EID = "v2_1482624"
S = A.AmpLocSetup(); F = 6; B = np.pi * F / (S.Q * S.beta)
cat = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "day", "M"]).set_index("id").loc[EID]; d = cat.day
loc = pd.read_csv(f"{L}/{d}/locations.csv").set_index("id").loc[EID]
am = pd.read_csv(f"{L}/{d}/amps.csv"); am = am[am.id == EID]
w = int(loc.amp_max_snr2_win)
g = am[(am.win == w) & (am.freq == F)].drop_duplicates("nslc"); g = g[g.nslc.isin(S.sta_index)].copy()
gg = g[g.snr >= 2]
fit = A.fit_window(gg.nslc.values, gg.amp.values, S, F)
idx = np.array([S.sta_index[n] for n in gg.nslc]); lnA = np.log(gg.amp.values)
res, _, _ = A._ls_surface(S.coarse_epi[..., idx], S.sta_el[idx], lnA, S.depvec, B, S.min_stas, S.restrict_slope)
R2 = res.max(-1)                                                       # best over depth, coarse grid
REF = pd.read_csv(f"{U}/ref_pnsn.csv"); p = REF[REF.cat_id == EID].iloc[0]
SUM = (46.85194, -121.76009); cl = np.cos(np.radians(SUM[0]))
xy = lambda la, lo: ((np.asarray(lo, float) - SUM[1]) * 111.32 * cl, (np.asarray(la, float) - SUM[0]) * 110.57)
ax_, ay_ = xy(fit["latitude"], fit["longitude"]); px_, py_ = xy(p.lat, p.lon); ex_, ey_ = xy(loc.enveloc_lat, loc.enveloc_lon)
err = float(np.hypot(ax_ - px_, ay_ - py_))
g["la"] = [S.sta[n][0] for n in g.nslc]; g["lo"] = [S.sta[n][1] for n in g.nslc]; g["x"], g["y"] = xy(g.la, g.lo); g["sta"] = g.nslc.str.split(".").str[1]
def line_fit(lat, lon, dep):
    """amplitude vs distance from a trial source; LS line of ln A + B r on ln r (AmpLoc's model); R²."""
    epi = A.epi_km(np.array([lat]), np.array([lon]), S.sta_lat[idx], S.sta_lon[idx])[0, 0]
    rr = np.sqrt(epi ** 2 + (dep + S.sta_el[idx]) ** 2); xv, yv = np.log(rr), lnA + B * rr
    sl, ic = np.polyfit(xv, yv, 1); pred = ic + sl * xv
    r2 = 1 - np.sum((yv - pred) ** 2) / np.sum((yv - yv.mean()) ** 2)
    return rr, sl, ic, r2
rb, slb, icb, r2b = line_fit(fit["latitude"], fit["longitude"], fit["depth"])
# a poor trial point: the coarse-grid node with the lowest R² among those within 8 km of the summit
LA_, LO_ = np.meshgrid(S.latvec, S.lonvec, indexing="ij"); gx, gy = xy(LA_, LO_)
cand = np.where((np.hypot(gx, gy) < 8) & (np.hypot(gx, gy) > 5)); kk = np.argmin(R2[cand]); ti, tj = cand[0][kk], cand[1][kk]
rt, slt, ict, r2t = line_fit(S.latvec[ti], S.lonvec[tj], fit["depth"]); tx, ty = gx[ti, tj], gy[ti, tj]
print(dict(day=d, win=w, n=len(gg), of=len(g), err=round(err, 2), r2b=round(r2b, 3), stored_r2=round(fit["residual"], 3), slope=round(slb, 2), trial=(round(tx, 1), round(ty, 1), round(r2t, 2)), M=cat.M))

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How AmpLoc locates an event", f"A real surface event (PNSN {p.evid}, {d}, M {cat.M:.1f}): find the point from which the shaking fades most smoothly")
# 1: one number per station
a = fig.add_axes([0.03, 0.21, 0.3, 0.55]); a.set_aspect("equal")
for _, r in g.iterrows():
    ok = r.snr >= 2; s_ = 30 + 160 * (np.log10(r.amp) - np.log10(g.amp).min()) / np.ptp(np.log10(g.amp))
    a.scatter(r.x, r.y, s=s_, marker="^", color=SU if ok else "white", edgecolor=INK, lw=0.8, zorder=3)
a.plot(px_, py_, "*", ms=15, color=OKC, mec=INK, mew=0.8, zorder=4)
a.set_xlim(gx.min(), gx.max()); a.set_ylim(gy.min(), gy.max()); a.set_xticks([]); a.set_yticks([]); [s.set_color(GRID) for s in a.spines.values()]
for sp in ("top", "right"): a.spines[sp].set_visible(True)
a.plot([gx.max() - 6, gx.max() - 1], [gy.max() - 1.5] * 2, color=INK, lw=2); a.text(gx.max() - 3.5, gy.max() - 1.0, "5 km", ha="center", fontsize=9.5)
a.plot(0, 0, "+", ms=10, color=INK, mew=1.5); a.text(0.5, -1.4, "summit", fontsize=9, color=INK2)
a.set_title("1. Shaking strength per station (6 Hz)", loc="left", fontsize=12, fontweight="bold", color=INK)
a.legend(handles=[Line2D([], [], marker="^", ls="", color=SU, mec=INK, ms=10, label="used: ≥ 2× noise (size = amplitude)"),
                  Line2D([], [], marker="^", ls="", color="white", mec=INK, ms=8, label="dropped: near noise"),
                  Line2D([], [], marker="*", ls="", color=OKC, mec=INK, ms=12, label="PNSN location")],
         loc="upper center", bbox_to_anchor=(0.5, -0.005), fontsize=9.5, frameon=False, handletextpad=0.3, ncol=2, columnspacing=0.8)
# 2: two trial points
for k, (rr, sl, ic, r2, ttl, col) in enumerate(((rt, slt, ict, r2t, f"Trial point {np.hypot(tx, ty):.0f} km from summit", BAD), (rb, slb, icb, r2b, "AmpLoc's best point", AMB))):
    b = fig.add_axes([0.4, 0.53 - k * 0.3, 0.24, 0.21])
    b.scatter(rr, lnA / np.log(10), s=28, color=SU, edgecolor=INK, lw=0.5, zorder=3)
    xs = np.linspace(rr.min() * 0.9, rr.max() * 1.05, 100); b.plot(xs, (ic + sl * np.log(xs) - B * xs) / np.log(10), color=col, lw=2.2)
    b.set_xscale("log"); b.set_xticks([2, 3, 5, 10, 20]); b.set_xticklabels(["2", "3", "5", "10", "20"]); b.minorticks_off(); b.set_xlabel("distance from trial point (km)" if k == 1 else "", fontsize=10); b.set_ylabel("log₁₀ amplitude", fontsize=10)
    b.tick_params(labelsize=9.5); b.grid(color=GRID, lw=0.6); b.set_axisbelow(True)
    b.text(0.97, 0.93, f"fit R² = {r2:.2f}", transform=b.transAxes, ha="right", va="top", fontsize=11, fontweight="bold", color=col)
    b.set_title(ttl, loc="left", fontsize=11, fontweight="bold", color=col)
    if k == 0: fig.text(0.4, 0.79, "2. Try a source point", fontsize=12, fontweight="bold", color=INK)
# 3: R² map
m = fig.add_axes([0.69, 0.25, 0.29, 0.51]); m.set_aspect("equal")
pc = m.pcolormesh(gx, gy, np.clip(R2, 0, 1), cmap="magma", shading="nearest", vmin=0, vmax=1)
m.scatter(gg.nslc.map(lambda n: xy(S.sta[n][0], S.sta[n][1])[0]), gg.nslc.map(lambda n: xy(S.sta[n][0], S.sta[n][1])[1]), marker="^", s=45, color="white", edgecolor=INK, lw=0.7, zorder=3)
m.plot(tx, ty, "X", ms=10, color=BAD, mec="white", mew=1, zorder=4)
m.plot(ax_, ay_, "o", ms=11, color=AMB, mec=INK, mew=1.2, zorder=5, label="AmpLoc location")
m.plot(px_, py_, "*", ms=15, color=OKC, mec=INK, mew=0.8, zorder=5, label=f"PNSN location ({err:.1f} km away)")
m.plot(ex_, ey_, "s", ms=8, color="white", mec=INK, mew=1, zorder=5, label="ENVELOC location")
m.set_xlim(gx.min(), gx.max()); m.set_ylim(gy.min(), gy.max()); m.set_xticks([]); m.set_yticks([])
m.legend(fontsize=9, loc="lower left", framealpha=0.9, edgecolor="none")
cb = fig.colorbar(pc, ax=m, orientation="horizontal", fraction=0.04, pad=0.03); cb.set_label("fit R² (bright = shaking fades smoothly from here)", fontsize=9.5); cb.ax.tick_params(labelsize=8.5); cb.outline.set_visible(False)
m.set_title("3. Score every grid point", loc="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.04, 0.125, f"Model: ln A = ln A₀ + n·ln r − B·r, with B = πf / (Qβ), f = 6 Hz, Q = 200, β = 3.5 km/s. A₀ and n are fitted at every grid point and depth;\n"
         f"the point with the highest R² is the location. Here {len(gg)} of {len(g)} stations pass the noise gate (≥ 5 needed). AmpLoc uses no timing, so it is an independent check.",
         fontsize=10.5, color=INK, va="top", linespacing=1.4)
foot(fig, "src/locate/amploc_fast.py (AmpLoc, Rainier config): station-corrected 6 Hz envelope amplitudes in 15 s windows; the strongest gated window is kept.\n"
          "Median error on 124 PNSN events with a real location: 2.6 km (ENVELOC 1.9 km).")
fig.savefig(f"{OUT}/7_amploc.png"); plt.close(fig)
