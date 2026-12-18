exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_head.py").read())
import sys; sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/dem"); import dem
from matplotlib.colors import LightSource
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain"); from pick_summit import STATIONS
SUM = (46.85194, -121.76009); cl = np.cos(np.radians(SUM[0]))
WX = pd.read_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/wx/wx_corr.csv")
PAR = WX[WX.name == "Paradise"].iloc[0]; OTH = WX[WX.name != "Paradise"]
def sxy(k): v = STATIONS[k]; return (v[1] - SUM[1]) * 111.32 * cl, (v[0] - SUM[0]) * 110.57
def hill(ax, R, z):
    dla, dlo = R / 110.57, R / (111.32 * cl)
    g = dem.grid(SUM[0] - dla, SUM[0] + dla, SUM[1] - dlo, SUM[1] + dlo, z); g = np.where(g < 0, 0, g)
    ax.imshow(LightSource(azdeg=315, altdeg=40).hillshade(g, vert_exag=1), cmap="Greys_r", extent=(-R, R, -R, R), vmin=-1.2, vmax=1.3, origin="upper", zorder=0)
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
lab = lambda ax, x, y, t, **k: ax.text(x, y, t, fontsize=k.pop("fs", 9.5), fontweight="bold", color=INK, zorder=9, linespacing=1.15,
                                       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), **k)

# ---------- 5: weather ----------
CC = json.load(open(f"{T}/climate_clean.json")); S = CC["all su"]["sens"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Does warming change surface events?", "Cleaned RCS + LO2 surface-event rate vs day-to-day weather at the Paradise weather station, and what that predicts")
a = fig.add_axes([0.19, 0.22, 0.25, 0.5])
rows = [("T_summer", "+1 °C, summer"), ("T_shoulder", "+1 °C, spring/autumn"), ("T_winter", "+1 °C, winter"), ("S_winter", "new snow ×2, winter"), ("P_summer", "rain ×2, summer")]
y = np.arange(len(rows))[::-1]
for yy, (k_, nm) in zip(y, rows):
    v, lo, hi = S[k_]; a.errorbar(v, yy, xerr=[[v - lo], [hi - v]], fmt="o", ms=10, color=SU, capsize=5, lw=2); a.text(hi + 0.004, yy, f"×{v:.3f}", fontsize=11, va="center", color=INK)
a.axvline(1, color=INK2, lw=1.2); a.set_yticks(y, [r_[1] for r_ in rows], fontsize=11.5); a.set_xlim(0.92, 1.1); a.spines["left"].set_visible(False)
a.set_xlabel("change in daily rate"); a.grid(axis="x", color=GRID); a.set_axisbelow(True); a.set_title("Response to a 3-day weather anomaly", loc="left", fontsize=13, fontweight="bold", color=INK, x=-0.62)
# middle: where the weather station is
R = 13.0; m = fig.add_axes([0.5, 0.2, 0.235, 0.235 * 12.8 / 7.2]); hill(m, R, 12)
for rr in (5, 10): m.add_patch(Circle((0, 0), rr, fill=False, ec=INK2, lw=0.9, ls=(0, (4, 3)), zorder=2)); m.text(-rr * 0.87 - 0.3, rr * 0.5 + 0.2, f"{rr} km", fontsize=8.5, color=INK2, zorder=3)
m.plot(0, 0, "*", ms=17, color=INK, mec="white", mew=1, zorder=8); lab(m, -7.2, -2.6, "summit\n4,392 m")
px, py = PAR.x, PAR.y; m.plot([0, px], [0, py], color=AMB, lw=2.2, zorder=6)
m.plot(px, py, "s", ms=11, color=AMB, mec=INK, mew=1, zorder=8); lab(m, px + 0.8, py - 1.6, "Paradise weather\n7.7 km S, 1,570 m")
for k, (dx, dy) in (("UW.RCS", (0.6, 0.5)), ("UW.LO2", (0.7, 0.4))):
    x, yv = sxy(k); m.plot(x, yv, "^", ms=10, color="white", mec=INK, mew=1.1, zorder=8)
    lab(m, x + dx, yv + dy, f"{k.split('.')[1]} {np.hypot(x, yv):.0f} km")
m.text(0, 1.02, "Where the weather is measured", transform=m.transAxes, fontsize=13, fontweight="bold", color=INK, va="bottom")
m.legend(handles=[Line2D([], [], marker="s", ls="", color=AMB, mec=INK, ms=9, label="weather station"), Line2D([], [], marker="^", ls="", color="white", mec=INK, ms=9, label="seismic station (count)")],
         loc="upper center", bbox_to_anchor=(0.5, -0.01), ncol=2, frameon=False, fontsize=9.5, handletextpad=0.3, columnspacing=1.0)
W = CC["weather_trend"]; wo = CC["all su"]["weather_only"]
t = fig.add_axes([0.77, 0.22, 0.21, 0.52]); t.axis("off")
t.text(0, 1.0, "From weather to 15 years", fontsize=13, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, f"Paradise 2010–25: summer Tmax\n+{W['tmax_jjas']:.1f} °C, peak snowpack\n−{abs(W['swe_peak']):.0f} mm.\n\n"
       f"Through these responses, that\nweather predicts ×{wo['f']:.2f} [{wo['lo']:.2f}–{wo['hi']:.2f}]\nin surface events.\n\n"
       "Observed: ×0.88, range incl. ×1.\nNo rate follows heat at any lag\n(3 months–2 years) or elevation.", fontsize=11.5, color=INK2, va="top", linespacing=1.45)
fig.text(0.04, 0.115, "Paradise is 7.7 km from the summit but 2,800 m lower, so its values are not summit values. The test uses only its day-to-day swings (anomalies),\n"
         "and those are shared over tens of km: sites 17–55 km away track its temperature swings at r = 0.87–0.97 (backup slide).", fontsize=11.5, color=INK, va="top", linespacing=1.45)
foot(fig, "data/trends/climate_clean.json, climate_lag.json; NRCS SNOTEL 679 (46.783, −121.748). Only short-term responses tested; slow effects build up over years.")
fig.savefig(f"{OUT}/5_weather.png"); plt.close(fig)

# ---------- 5b: how far Paradise weather carries ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Paradise weather is regional weather", "13 other SNOTEL weather stations around Rainier, 2010–25: how closely their day-to-day swings follow Paradise")
R = 58.0; m = fig.add_axes([0.04, 0.2, 0.3, 0.3 * 12.8 / 7.2]); hill(m, R, 10)
m.add_patch(Circle((0, 0), 9, fill=False, ec=INK, lw=1.1, ls=(0, (3, 2)), zorder=3))
cmap = plt.get_cmap("Blues"); nrm = plt.Normalize(0.75, 1.0)
m.scatter(OTH.x, OTH.y, s=70, c=OTH.r_t, cmap=cmap, norm=nrm, edgecolors=INK, linewidths=0.9, zorder=7)
OFF5 = {"Mowich": (-1, 1), "Skate Creek": (0, -1), "Huckleberry Creek": (-1, 1), "White Pass E.S.": (1.3, 0.6), "Pigtail Peak": (0, -1), "Lynn Lake": (-1, 1), "Bumping Ridge": (-1, 1)}
for _, r_ in OTH.iterrows():
    sx, sy = OFF5.get(r_["name"], (1, 1))
    m.text(r_.x + sx * 2.2, r_.y + sy * 2.6, f"{r_.r_t:.2f}", fontsize=9, fontweight="bold", color=INK, ha="center", va="center", zorder=9,
           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))
m.plot(PAR.x, PAR.y, "s", ms=10, color=AMB, mec=INK, mew=1, zorder=8); m.plot(0, 0, "*", ms=15, color=INK, mec="white", mew=1, zorder=8)
lab(m, PAR.x + 3, PAR.y - 8, "Paradise", fs=9.5); lab(m, -14, 4, "summit", fs=9.5)
for rr in (20, 40): m.add_patch(Circle((PAR.x, PAR.y), rr, fill=False, ec=INK2, lw=0.8, ls=(0, (4, 3)), zorder=2))
m.text(0, 1.02, "Temperature-swing correlation with Paradise", transform=m.transAxes, fontsize=12, fontweight="bold", color=INK, va="bottom")
m.text(0.02, 0.02, "dashed: 20, 40 km from Paradise; solid ring: the 9 km event zone", transform=m.transAxes, fontsize=8.5, color=INK, zorder=9,
       bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
b = fig.add_axes([0.45, 0.24, 0.3, 0.46])
for col, c_, mk, nm in (("r_t", SU, "o", "temperature (3-day Tmax anomaly)"), ("r_rain", EQ, "s", "rain (daily, log)"), ("r_snow_winter", MUTED, "D", "new snow (winter, daily SWE gain)")):
    b.plot(OTH.d_paradise, OTH[col], mk, color=c_, ms=8, ls="", label=nm, mec="white", mew=0.8)
b.axvline(PAR.d_summit, color=AMB, lw=2); b.text(PAR.d_summit + 1, 0.06, "Paradise →\nsummit 7.7 km", fontsize=10, color=INK, va="bottom")
b.set_xlim(0, 60); b.set_ylim(0, 1.02); b.set_xlabel("distance from Paradise (km)"); b.set_ylabel("correlation with Paradise (r)")
b.grid(color=GRID); b.set_axisbelow(True); b.tick_params(labelsize=11)
b.legend(loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=10, labelspacing=0.25, handletextpad=0.3)
t = fig.add_axes([0.79, 0.22, 0.19, 0.5]); t.axis("off")
tr = OTH.tmax_jjas_15yr.dropna()
t.text(0, 1.0, "Warming is regional", fontsize=13, fontweight="bold", color=INK, va="top")
t.text(0, 0.9, f"Summer Tmax change\n2010–25 at {len(tr)} other sites:\n+{tr.min():.1f} to +{tr.max():.1f} °C\n(Paradise +{PAR.tmax_jjas_15yr:.1f} °C).\n\n"
       "Not tested: the height gap.\nThe summit is 2,800 m above\nParadise; a high site (Camp\nMuir, 3,100 m) would test it.", fontsize=11.5, color=INK2, va="top", linespacing=1.45)
fig.text(0.04, 0.115, f"Temperature swings track Paradise at r = {OTH.r_t.min():.2f}–{OTH.r_t.max():.2f} even 17–55 km away: the event zone (≤ 9 km out) has the same warm and cold spells.\n"
         f"Rain tracks at {OTH.r_rain.min():.2f}–{OTH.r_rain.max():.2f}; new snow is patchier ({OTH.r_snow_winter.min():.2f}–{OTH.r_snow_winter.max():.2f}), so the snow response is the least transferable.", fontsize=11.5, color=INK, va="top", linespacing=1.45)
foot(fig, "NRCS SNOTEL daily data (report generator), 2010–25; anomalies as in src/trends/climate_clean.py. Paradise snow on the slide before uses depth gain, here SWE gain.")
fig.savefig(f"{OUT}/5b_weather_reach.png"); plt.close(fig)
