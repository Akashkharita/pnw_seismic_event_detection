# glacier slide 1: where surface events are, with terrain, snouts, and event share vs ice area. exec'd from ch13_figs.py
sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/dem"); import dem
from matplotlib.colors import LightSource, Normalize
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from scipy.ndimage import gaussian_filter
R = 11.0; cl = np.cos(np.radians(SF.SUMMIT[0]))
Z = dem.grid(SF.SUMMIT[0] - R / 110.57, SF.SUMMIT[0] + R / 110.57, SF.SUMMIT[1] - R / (111.32 * cl), SF.SUMMIT[1] + R / (111.32 * cl), 12)
Z = np.where(Z < 0, 0, Z); gx = np.linspace(-R, R, Z.shape[1]); gy = np.linspace(R, -R, Z.shape[0])
elev = lambda x, y: Z[np.clip(np.searchsorted(-gy, -np.asarray(y)), 0, len(gy) - 1), np.clip(np.searchsorted(gx, np.asarray(x)), 0, len(gx) - 1)]
GX, GY = np.meshgrid(gx, gy); cells = np.c_[GX.ravel(), GY.ravel()]

vc = sub.glacier.value_counts(normalize=True)
AREA = {}; ZM = {}; SNOUT = {}
for nm in dict(G):
    rings = [r_ for n_, r_ in G if n_ == nm]
    AREA[nm] = sum(0.5 * abs(np.dot(r_[:, 0], np.roll(r_[:, 1], 1)) - np.dot(r_[:, 1], np.roll(r_[:, 0], 1))) for r_ in rings)
    if nm in vc.index and nm != "Snow":
        verts = np.concatenate(rings); codes = np.concatenate([[MPath.MOVETO] + [MPath.LINETO] * (len(r_) - 1) for r_ in rings])
        ZM[nm] = float(Z.ravel()[MPath(verts, codes).contains_points(cells)].mean())     # mean surface height of the ice
        big_ring = max(rings, key=len); e = elev(big_ring[:, 0], big_ring[:, 1]); SNOUT[nm] = (*big_ring[np.argmin(e)], float(e.min()))
ICE = sum(AREA.values())
GL = [k for k in vc.index if k not in ("off-ice", "Snow")][:10]
BL = plt.get_cmap("Blues"); NS = Normalize(0, max(vc[k] for k in GL))

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Surface events sit high on the mountain", f"{len(near):,} located surface events 2021–25 on the 2021 NPS glacier outlines; terrain from a 30 m elevation model")
a = fig.add_axes([0.03, 0.135, 0.43, 0.695])
a.imshow(LightSource(azdeg=315, altdeg=40).hillshade(Z, vert_exag=1), cmap="Greys_r", extent=(-R, R, -R, R), vmin=-1.4, vmax=1.4, origin="upper", zorder=0)
for nm in dict(G):
    rings = [r_ for n_, r_ in G if n_ == nm]
    verts = np.concatenate(rings); codes = np.concatenate([[MPath.MOVETO] + [MPath.LINETO] * (len(r_) - 1) for r_ in rings])
    fc = "#d8d6cf" if nm == "Snow" else BL(0.1 + 0.85 * NS(vc.get(nm, 0))) if nm in GL else "#e8f1f7"
    a.add_patch(PathPatch(MPath(verts, codes), fc=fc, ec="#1d3a4f", lw=0.7, alpha=0.85, zorder=1))
cs = a.contour(gx, gy, gaussian_filter(Z, 2), levels=[2000, 2500, 3000, 3500, 4000], colors="#6b5a45", linewidths=0.6, alpha=0.8, zorder=2)
a.clabel(cs, fmt=lambda v: f"{v:,.0f} m", fontsize=8, inline=True, inline_spacing=2)
H, xe, ye = np.histogram2d(near.x, near.y, bins=96, range=[[-12, 12], [-12, 12]]); H = gaussian_filter(H.T, 2.0)
hs = np.sort(H.ravel())[::-1]; cq = np.cumsum(hs) / hs.sum(); lev = sorted(hs[np.searchsorted(cq, q)] for q in (0.9, 0.5))
a.contour((xe[:-1] + xe[1:]) / 2, (ye[:-1] + ye[1:]) / 2, H, levels=lev, colors=[BAD], linewidths=[1.2, 2.6], zorder=3)
for nm in GL:
    sx, sy, se = SNOUT[nm]; a.plot(sx, sy, "v", ms=7, color=INK, mec="white", mew=0.8, zorder=5)
    a.text(sx, sy - 0.35, nm, fontsize=8.5, fontweight="bold", color=INK, ha="center", va="top", zorder=6,
           bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
a.plot(0, 0, "*", ms=17, color=AMB, mec=INK, mew=0.8, zorder=6); a.text(0.4, 0.35, "summit\n4,392 m", fontsize=9, fontweight="bold", color=INK, zorder=6,
                                                                       bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
a.set_xlim(-R, R); a.set_ylim(-R, R); a.set_aspect("equal"); a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
a.plot([-10.4, -5.4], [-10.4, -10.4], color=INK, lw=2.5); a.text(-7.9, -10.0, "5 km", ha="center", fontsize=10, fontweight="bold")
from matplotlib.lines import Line2D
from matplotlib.cm import ScalarMappable
cin = a.inset_axes([0.62, 0.07, 0.33, 0.025], zorder=9); cbm = fig.colorbar(ScalarMappable(NS, BL), cax=cin, orientation="horizontal")
cbm.ax.xaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); cbm.ax.tick_params(labelsize=8.5, length=2); cbm.outline.set_visible(False)
cin.set_xlim(0, NS.vmax); cbm.ax.xaxis.set_ticks_position("bottom")
from matplotlib.patches import Rectangle
a.add_patch(Rectangle((0.6, 0.015), 0.38, 0.13, transform=a.transAxes, fc="white", ec="none", alpha=0.88, zorder=7))
a.text(0.62, 0.105, "glacier fill = its share of events", transform=a.transAxes, fontsize=9, fontweight="bold", color=INK, va="bottom", zorder=8)
a.legend(handles=[Line2D([], [], color=BAD, lw=2.6, label="half of all events inside"), Line2D([], [], color=BAD, lw=1.2, label="90% of events inside"),
                  Line2D([], [], marker="v", ls="", color=INK, ms=7, label="glacier snout (lowest point)"), Line2D([], [], color="#6b5a45", lw=0.8, label="elevation contour"), PathPatch(MPath([[0, 0]]), fc="#d8d6cf", ec="#1d3a4f", label="snow patches (not a glacier)")],
         loc="upper left", bbox_to_anchor=(-0.01, -0.005), ncol=3, frameon=False, fontsize=9, handletextpad=0.35, columnspacing=0.9)

b = fig.add_axes([0.575, 0.24, 0.29, 0.56])
nz = Normalize(1800, 3200); zc = plt.get_cmap("viridis")
xs = np.array([AREA[k] / ICE for k in GL]); ys = np.array([vc[k] for k in GL]); zs = np.array([ZM[k] for k in GL])
m = max(xs.max(), ys.max()) * 1.12
b.plot([0, m], [0, m], color=MUTED, lw=1.2, ls="--", zorder=1); b.text(m * 0.6, m * 0.63, "share = area", color=MUTED, fontsize=10, ha="center", rotation=45, rotation_mode="anchor")
b.fill_between([0, m], [0, m], [m, m], color="#f4f3ee", zorder=0); b.text(0.004, m * 0.95, "more events\nthan its size", color=INK2, fontsize=10, va="top")
b.text(m * 0.97, 0.006, "fewer events\nthan its size", color=INK2, fontsize=10, ha="right", va="bottom")
sc = b.scatter(xs, ys, c=zs, cmap=zc, norm=nz, s=90, edgecolor=INK, lw=0.6, zorder=3)
OFFS = {"Emmons": (-10, 0, "right"), "Winthrop": (8, -4, "left"), "Tahoma": (8, -6, "left"), "Nisqually": (-8, 4, "right"), "Ingraham": (-8, 2, "right"),
        "Cowlitz": (8, -2, "left"), "Liberty Cap": (8, 4, "left"), "S. Mowich": (10, -10, "left"), "Kautz": (0, -13, "center"), "Carbon": (8, 6, "left")}
for k, x_, y_ in zip(GL, xs, ys):
    dx, dy, ha = OFFS.get(k, (8, 0, "left"))
    b.annotate(f"{k} ×{y_ / x_:.1f}", (x_, y_), xytext=(dx, dy), textcoords="offset points", fontsize=9.5, ha=ha, va="center", color=INK, zorder=4)
b.set_xlim(0, m); b.set_ylim(0, m); b.set_aspect("equal"); b.set_xticks(np.arange(0, m, 0.05)); b.set_yticks(np.arange(0, m, 0.05))
b.xaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); b.yaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%")
b.set_xlabel("share of the mountain's ice area"); b.set_ylabel("share of surface events")
b.set_title("Event share vs glacier size", loc="left", fontsize=13, fontweight="bold", color=INK)
cax = fig.add_axes([0.9, 0.24, 0.012, 0.56]); cb = fig.colorbar(sc, cax=cax); cb.set_label("mean ice surface height (m)", fontsize=10.5); cb.ax.tick_params(labelsize=9)
cb.outline.set_visible(False)
dk = np.hypot(near.x, near.y); ze = elev(near.x.to_numpy(), near.y.to_numpy())
fig.text(0.545, 0.15, f"Half of all events lie within {np.median(dk):.1f} km of the summit (median ground height\n"
         f"{round(float(np.median(ze)), -2):,.0f} m); the snouts sit at 1,200–2,100 m. Emmons leads mostly because it is\n"
         "the largest glacier. High glaciers (yellow) get more events than their size;\nlong, low-reaching Carbon gets only a third of its share.",
         fontsize=10.5, color=INK, va="top", linespacing=1.4)
foot(fig, f"Ice {ICE:.0f} km² (NPS 2021). Glacier = outline a location falls in, else nearest within 1 km. Snow patches (283 snowfields, {100 * vc['Snow']:.0f}%) "
          "and off-ice left out. Locations ±~2 km.")
fig.savefig(f"{OUT}/1_where.png"); plt.close(fig)
print({k: (round(AREA[k] / ICE, 3), round(vc[k], 3), round(ZM[k]), round(SNOUT[k][2])) for k in GL}, round(float(np.median(ze))), round(float((ze > 3000).mean()), 2))
