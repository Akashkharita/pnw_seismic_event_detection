# Intro slide 5: the PNSN catalog used as the reference for v1 (map + counts). Same filters as fig_data.py.
exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch1_figs.py").read().split("# ---------- 1: detection at one station ----------")[0])
import sys
sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/dem"); import dem
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv"); P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")]
LIM = {"eq": 75, "su": 20, "px": 100}
P = P[P.apply(lambda r: r.dist <= LIM[r.etype], axis=1)].copy()
SUM = (46.85194, -121.76009); cl = np.cos(np.radians(SUM[0]))
P["x"] = (P.lon - SUM[1]) * 111.32 * cl; P["y"] = (P.lat - SUM[0]) * 110.57; P["year"] = P.t0.dt.year
STL = pd.read_csv(f"{R0}/data/trends/stations.csv").dropna(subset=["lat", "lon"]); STL["x"] = (STL.lon - SUM[1]) * 111.32 * cl; STL["y"] = (STL.lat - SUM[0]) * 110.57
CL3 = ["eq", "su", "px"]; cnt = P.etype.value_counts().reindex(CL3)
su = P[P.etype == "su"]
pinned = (np.min(np.hypot(su.x.to_numpy()[:, None] - STL.x.to_numpy()[None], su.y.to_numpy()[:, None] - STL.y.to_numpy()[None]), 1) <= 0.1).mean()

def hill(ax, R, z):
    g = dem.grid(SUM[0] - R / 110.57, SUM[0] + R / 110.57, SUM[1] - R / (111.32 * cl), SUM[1] + R / (111.32 * cl), z); g = np.where(g < 0, 0, g)
    ax.imshow(LightSource(azdeg=315, altdeg=40).hillshade(g, vert_exag=1), cmap="Greys_r", extent=(-R, R, -R, R), vmin=-1.6, vmax=1.4, origin="upper", zorder=0)
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
def ring(ax, r, lab, col=INK2):
    tt = np.linspace(0, 2 * np.pi, 300); ax.plot(r * np.sin(tt), r * np.cos(tt), color=col, lw=1, ls=(0, (4, 3)), zorder=2)
    ax.text(r * 0.72, -r * 0.72, lab, fontsize=9.5, color=col, fontweight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The reference: the PNSN catalog, 2010–2025", f"{len(P):,} analyst-reviewed events used to check v1, each class within the distance v1 can be expected to see it",
     eb="QUAKEXNET ON RAINIER")
a = fig.add_axes([0.02, 0.07, 0.36, 0.74]); R = 105; hill(a, R, 8)
for c in ["eq", "px", "su"]:
    k = P[P.etype == c]; a.scatter(k.x, k.y, s=4 if c != "px" else 9, color=COL[c], alpha=0.5 if c == "eq" else 0.8, lw=0, zorder=3)
ring(a, 20, "20 km: su", COL["su"]); ring(a, 75, "75 km: eq", COL["eq"]); ring(a, 100, "100 km: px", COL["px"])
a.plot(0, 0, "*", ms=13, color=AMB, mec=INK, mew=0.7, zorder=5)
a.plot([-98, -48], [-98, -98], color=INK, lw=2.5); a.text(-73, -94, "50 km", ha="center", fontsize=9.5, fontweight="bold")
a.set_title("Whole region", loc="left", fontsize=12.5, fontweight="bold", color=INK)
b = fig.add_axes([0.39, 0.07, 0.3, 0.74]); R2 = 21; hill(b, R2, 11)
k = P[(P.etype == "eq") & (np.hypot(P.x, P.y) <= R2 * 1.42)]; b.scatter(k.x, k.y, s=6, color=COL["eq"], alpha=0.45, lw=0, zorder=2)
su["px_"] = su.x.round(2); su["py_"] = su.y.round(2); grp = su.groupby(["px_", "py_"]).size()
spread = su[su.set_index(["px_", "py_"]).index.map(grp).to_numpy() < 10]
b.scatter(spread.x, spread.y, s=10, color=COL["su"], alpha=0.8, lw=0, zorder=4)
for (x_, y_), n_ in grp[grp >= 10].items():                               # PNSN placeholder points: many su on one spot
    b.scatter(x_, y_, s=40 + n_ * 0.9, color=COL["su"], alpha=0.75, edgecolor="white", lw=1, zorder=5)
    b.text(x_ + 1.2, y_ + 1.0, f"{n_:,}", fontsize=9.5, fontweight="bold", color=COL["su"], zorder=6, bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85))
near = STL[np.hypot(STL.x, STL.y) <= 20]
b.plot(near.x, near.y, "^", ms=7, color="white", mec=INK, mew=0.9, zorder=4, ls="")
ring(b, 20, "20 km", COL["su"]); b.plot(0, 0, "*", ms=13, color=AMB, mec=INK, mew=0.7, zorder=5)
b.plot([-19.5, -9.5], [-19.5, -19.5], color=INK, lw=2.5); b.text(-14.5, -18.6, "10 km", ha="center", fontsize=9.5, fontweight="bold")
b.set_title("Zoom: the volcano (△ stations)", loc="left", fontsize=12.5, fontweight="bold", color=INK)
c_ = fig.add_axes([0.75, 0.53, 0.22, 0.26])
c_.barh(range(3), cnt.values, color=[COL[c] for c in CL3], height=0.62)
for i, (c, v) in enumerate(cnt.items()): c_.text(v + cnt.max() * 0.02, i, f"{v:,}", va="center", fontsize=11, color=INK)
c_.set_yticks(range(3), [f"{NAME[c]}\n(≤ {LIM[c]} km)" for c in CL3], fontsize=10); c_.invert_yaxis(); c_.set_xticks([]); c_.spines["bottom"].set_visible(False)
c_.set_xlim(0, cnt.max() * 1.3); c_.set_title("Events by class", loc="left", fontsize=12.5, fontweight="bold", color=INK)
d = fig.add_axes([0.75, 0.13, 0.22, 0.3]); py = P.groupby(["year", "etype"]).size().unstack(fill_value=0).reindex(columns=CL3)
bot = np.zeros(len(py))
for c in CL3: d.bar(py.index, py[c], bottom=bot, color=COL[c], width=0.8); bot += py[c].to_numpy()
d.set_xticks([2010, 2015, 2020, 2025]); d.tick_params(labelsize=9.5); d.grid(axis="y", color=GRID); d.set_axisbelow(True)
d.set_title("Events per year", loc="left", fontsize=12.5, fontweight="bold", color=INK)
d.annotate("July 2025\nswarm", (2025, py.loc[2025].sum()), (2019.2, py.loc[2025].sum() * 0.92), fontsize=9.5, color=INK, va="center", arrowprops=dict(arrowstyle="->", color=INK, lw=0.8))
foot(fig, f"PNSN (UW) catalog, /data/wsd01/ak287/live/pnsn.csv; distance from the summit. Big blue circles: {pinned:.0%} of PNSN surface events sit exactly on\n"
          "a station (a placeholder location, not a real one); the number is how many share that point.")
fig.savefig(f"{OUT}/5_pnsn.png"); plt.close(fig)
print(cnt.to_dict(), round(pinned, 3), py.sum(1).to_dict())
