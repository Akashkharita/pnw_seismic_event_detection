exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_head.py").read())
import sys; sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/dem"); import dem
from matplotlib.colors import LightSource, TwoSlopeNorm
from matplotlib.patches import Wedge, Circle
from matplotlib.lines import Line2D
import matplotlib.cm as cm
SD = json.load(open("/home/ak287/pnw_seismic_event_detection/data/trends/side_shares.json"))
SUM = (46.85194, -121.76009); coslat = np.cos(np.radians(SUM[0])); R = 12.5
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain"); from pick_summit import STATIONS
EARLY = ["UW.STAR", "UW.RCM", "UW.RCS", "UW.RER", "UW.FMW", "UW.LO2", "UW.RVC", "CC.OBSR", "CC.PANH"]   # LON sits with LO2
CORE = ["CC.OBSR", "UW.FMW", "UW.LO2", "UW.RCM", "UW.RCS", "UW.RER"]
def sxy(k): v = STATIONS[k]; return (v[1] - SUM[1]) * 111.32 * coslat, (v[0] - SUM[0]) * 110.57
OFF = {"STAR": (-0.3, -1.0), "RCM": (-0.5, -1.0), "RCS": (-1.2, 0.5), "RER": (0, -1.0), "FMW": (0.5, 0.8), "LO2": (1.4, 0.7), "OBSR": (0, 0.9), "PANH": (0.2, 0.9)}
def stations(ax, keys, warn=()):
    for k in keys:
        x, y = sxy(k); s = k.split(".")[1]; lab = "LO2/LON" if s == "LO2" and len(keys) > 6 else s
        if np.hypot(x, y) > R:   # off the map: arrow at the edge
            a = np.arctan2(y, x); ex, ey = (R - 0.6) * np.cos(a), (R - 0.6) * np.sin(a)
            ax.annotate("", xy=(ex - 0.2, ey + 0.2), xytext=(ex + 1.6, ey - 1.0), arrowprops=dict(arrowstyle="-|>", color=AMB if s in warn else INK, lw=1.6), zorder=8)
            ax.text(ex + 1.6, ey - 1.3, f"{s} ({np.hypot(x, y):.0f} km)", fontsize=8.5, fontweight="bold", color=INK, ha="center", va="top", zorder=9,
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85)); continue
        ax.plot(x, y, "^", ms=9, color=AMB if s in warn else "white", mec=INK, mew=1, zorder=8)
        dx, dy = OFF.get(s, (0.5, 0.6))
        ax.text(x + dx, y + dy, lab, fontsize=8.5, fontweight="bold", color=INK, ha="center", va="center", zorder=9,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.85))

SEC = [("NE", 15, 85), ("E", 85, 145), ("S", 145, 205), ("SW", 205, 255), ("W", 255, 315), ("N", 315, 375)]
GL = {"N": "Russell, Carbon", "NE": "Winthrop, Emmons", "E": "Fryingpan, Ingraham, Cowlitz", "S": "Nisqually, Wilson, Kautz",
      "SW": "Success, Pyramid, Tahoma", "W": "Puyallup, Mowich, Edmunds", "summit": "< 1.5 km from the summit", "far": "> 9 km from the summit"}
cmap = plt.get_cmap("RdBu_r"); norm = TwoSlopeNorm(vcenter=0, vmin=-1.5, vmax=1.5)
col = lambda f: cmap(norm(np.log2(f)))
dla, dlo = R / 110.57, R / (111.32 * coslat)
g = dem.grid(SUM[0] - dla, SUM[0] + dla, SUM[1] - dlo, SUM[1] + dlo, 12); g = np.where(g < 0, 0, g)
HS = LightSource(azdeg=315, altdeg=40).hillshade(g, vert_exag=1)
def fmap(ax, d, title, sub):
    global fig
    ax.imshow(HS, cmap="Greys_r", extent=(-R, R, -R, R), vmin=-1.2, vmax=1.3, origin="upper", zorder=0)
    ax.add_patch(Wedge((0, 0), R * 1.5, 0, 360, width=R * 1.5 - 9, color=col(d["far"]["f"]["f"]), alpha=0.45, lw=0, zorder=1))
    for k, a0, a1 in SEC:   # compass azimuth -> matplotlib angle
        ax.add_patch(Wedge((0, 0), 9, 90 - a1, 90 - a0, width=7.5, fc=col(d[k]["f"]["f"]), ec="white", lw=1.5, alpha=0.72, zorder=2))
        am = np.radians({"N": 357, "NE": 60, "E": 112, "SW": 220}.get(k, (a0 + a1) / 2)); f = d[k]["f"]; rr = {"NE": 6.0, "SW": 4.7}.get(k, 5.4)
        ax.text(rr * np.sin(am), rr * np.cos(am), f"{k}\n×{f['f']:.2f}" + ("*" if f["hi"] < 1 or f["lo"] > 1 else ""), ha="center", va="center",
                fontsize=10.5, fontweight="bold", color=INK, zorder=4, linespacing=1.1)
    ax.add_patch(Circle((0, 0), 1.5, fc=col(d["summit"]["f"]["f"]), ec="white", lw=1.5, zorder=3))
    fs_ = d["summit"]["f"]; ax.text(0, 0, f"×{fs_['f']:.2f}" + ("*" if fs_["hi"] < 1 or fs_["lo"] > 1 else ""), ha="center", va="center", fontsize=9, fontweight="bold", color=INK, zorder=5)
    f = d["far"]["f"]; ax.text(-R + 0.4, -R + 0.4, f"far ×{f['f']:.2f}" + ("*" if f["hi"] < 1 or f["lo"] > 1 else ""), fontsize=10.5, fontweight="bold", color=INK, zorder=5,
                               bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values(): s_.set_visible(False)
    x0 = ax.get_position().x0
    fig.text(x0, 0.742, title, fontsize=12.5, fontweight="bold", color=INK, va="bottom")
    fig.text(x0, 0.735, sub, fontsize=10, color=INK2, va="top", linespacing=1.3)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A flank 'shift' that was the station set", "15-year change in each side's share of located surface events: same events, same days, located with two station sets.\nLocation = median of the first-arrival-pick and envelope-onset locations (not the catalog location, not ENVELOC)")
W_ = 0.235; H_ = W_ * 12.8 / 7.2
m1 = fig.add_axes([0.04, 0.24, W_, H_]); fmap(m1, SD["changing"], "2010 stations (whichever were up)", "STAR, RCM, RCS, RER, FMW, LON, LO2,\nRVC, OBSR, PANH (orange: often down)"); stations(m1, EARLY, warn=("STAR", "RVC"))
m2 = fig.add_axes([0.32, 0.24, W_, H_]); fmap(m2, SD["core"], "Six stations up all 16 years", "OBSR, FMW, LO2, RCM, RCS, RER\n(only days when all six were up)"); stations(m2, CORE)
ca = fig.add_axes([0.1, 0.16, 0.4, 0.022]); cb = fig.colorbar(cm.ScalarMappable(norm=norm, cmap=cmap), cax=ca, orientation="horizontal")
cb.set_ticks(np.log2([0.4, 0.5, 0.71, 1, 1.41, 2, 2.5])); cb.set_ticklabels(["×0.4", "×0.5", "×0.7", "×1", "×1.4", "×2", "×2.5"]); cb.ax.tick_params(labelsize=10); cb.outline.set_visible(False)
fig.text(0.3, 0.19, "smaller share  ←  15-year change of share  →  larger share", ha="center", fontsize=10.5, color=INK2)
# right: every side with its 90% range
b = fig.add_axes([0.70, 0.245, 0.28, 0.39]); order = ["summit", "N", "NE", "E", "S", "SW", "W", "far"]; y = np.arange(len(order))[::-1]
for tag, c_, dy, mk in (("changing", MUTED, 0.17, "s"), ("core", SU, -0.17, "o")):
    for yy, k in zip(y, order):
        f = SD[tag][k]["f"]; b.plot([f["lo"], f["hi"]], [yy + dy] * 2, color=c_, lw=2); b.plot(f["f"], yy + dy, mk, color=c_, ms=7)
b.axvline(1, color=INK2, lw=1.1); b.set_xscale("log"); b.set_xticks([0.25, 0.5, 1, 2], ["×0.25", "×0.5", "×1", "×2"]); b.minorticks_off(); b.set_xlim(0.14, 3.2)
b.set_yticks(y, [{"summit": "summit", "far": "far"}.get(k, k) for k in order], fontsize=11.5); b.grid(axis="x", color=GRID); b.set_axisbelow(True)
b.tick_params(axis="x", labelsize=10.5)
b.text(0, 1.25, "Every side, 90% range", transform=b.transAxes, fontsize=13, fontweight="bold", color=INK, va="bottom")
b.text(0, 1.115, "", transform=b.transAxes)
b.legend(handles=[Line2D([], [], color=MUTED, marker="s", lw=2, label="2010 stations, whichever up"), Line2D([], [], color=SU, marker="o", lw=2, label="six constant stations")],
         loc="lower left", bbox_to_anchor=(0, 1.0), frameon=False, fontsize=10, ncol=1, handlelength=1.6, labelspacing=0.25)
fig.text(0.04, 0.118, "2010 stations: events seem to move south and to the summit, away from W, N and far. Six constant stations: that pattern is gone.\nOnly the summit edges up (×1.34, borderline: with 8 sides at 90%, about one such is expected by chance). * = range excludes ×1.\nShare = that side's events ÷ all located events that year, so the number of days counted cancels. Sides 1.5–9 km out by compass direction; far = beyond 9 km.",
         fontsize=10.5, color=INK, va="top", linespacing=1.35)
foot(fig, "2,491 days, all six up. Binomial fit of yearly share, 90% range by resampling years. Summit vs all su incl. unlocated: ×1.19 [0.89–1.52]. src/trends/side_shares.py")
fig.savefig(f"{OUT}/4_sides.png"); plt.close(fig)
