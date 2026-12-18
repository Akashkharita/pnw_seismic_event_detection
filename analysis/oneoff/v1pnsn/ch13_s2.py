# glacier slide 2: how sharp are the locations? map of reference errors by river basin + hit rate per unit. exec'd from ch13_figs.py
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/trends"); import basins as BS
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch
from matplotlib.lines import Line2D
M = pd.read_csv(f"{T}/basin_match_refs.csv"); BM = json.load(open(f"{T}/basin_match.json"))
FL = M[~M.s_p.isin(["summit", "far"])]
R2 = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_errors.csv"); e = R2[(R2.method == "onset_median") & (R2.cls == "su")].err_km.dropna()
wd = pd.Series({k: width[k] for k in big})
BC = {"White": "#9ec9e2", "Cowlitz": "#c7b3dc", "Nisqually": "#f3c98b", "Puyallup": "#a9d8a6", "Carbon": "#e8a9a2"}
OK, NEXT, FAR = "#1baf7a", "#eda100", "#d03b3b"
O = BS.ORDER; nbr = lambda a, b: abs(O.index(a) - O.index(b)) in (1, len(O) - 1)

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Can the locations tell glaciers apart?", f"{len(e)} PNSN surface events with a real location: where PNSN put them vs where our catalog puts them")
a = fig.add_axes([0.02, 0.06, 0.44, 0.76]); a.set_aspect("equal")
for nm in dict(G):
    rings = [r_ for n_, r_ in G if n_ == nm]
    verts = np.concatenate(rings); codes = np.concatenate([[MPath.MOVETO] + [MPath.LINETO] * (len(r_) - 1) for r_ in rings])
    a.add_patch(PathPatch(MPath(verts, codes), fc=BC[BS.OF[nm]] if nm in BS.OF else "#eeeeea", ec="white", lw=0.4, zorder=1))
for b_ in O:                                                   # basin name at the mean of its glaciers' outer parts
    xy = np.concatenate([r_ for n_, r_ in G if BS.OF.get(n_) == b_]); rr = np.hypot(xy[:, 0], xy[:, 1]); k = rr > np.percentile(rr, 60)
    cx, cy = xy[k, 0].mean(), xy[k, 1].mean(); f = 8.4 / max(np.hypot(cx, cy), 1)
    a.text(cx * f, cy * f, b_.upper(), fontsize=11, fontweight="bold", color=INK2, ha="center", va="center", zorder=2)
for _, r in FL.iterrows():
    col = OK if r.b_p == r.b_c else NEXT if nbr(r.b_p, r.b_c) else FAR
    a.annotate("", (r.x_c, r.y_c), (r.x_p, r.y_p), arrowprops=dict(arrowstyle="-|>", color="#5f5e5a", lw=0.6, alpha=0.45, mutation_scale=6), zorder=3)
    a.plot(r.x_p, r.y_p, "o", ms=6.5, color=col, mec="white", mew=0.6, zorder=4)
a.plot(0, 0, "*", ms=15, color=AMB, mec=INK, mew=0.8, zorder=5)
a.set_xlim(-9.5, 9.5); a.set_ylim(-9.5, 9.5); a.set_xticks([]); a.set_yticks([]); [sp.set_visible(False) for sp in a.spines.values()]
a.plot([-9.2, -4.2], [-9.2, -9.2], color=INK, lw=2.5); a.text(-6.7, -8.8, "5 km", ha="center", fontsize=10, fontweight="bold")
a.legend(handles=[Line2D([], [], marker="o", ls="", color=OK, mec="white", ms=7, label="PNSN location; ours in same basin"),
                  Line2D([], [], marker="o", ls="", color=NEXT, mec="white", ms=7, label="ours in the next basin"),
                  Line2D([], [], marker="o", ls="", color=FAR, mec="white", ms=7, label="ours in a farther basin"),
                  Line2D([], [], color="#5f5e5a", lw=1, label="arrow → our location")], loc="upper right", bbox_to_anchor=(1.06, 1.03), fontsize=9.5,
         frameon=True, framealpha=0.92, edgecolor="none", handlelength=1.2)

h = fig.add_axes([0.55, 0.55, 0.40, 0.24])
h.hist(e.clip(upper=10), bins=np.arange(0, 10.5, 0.5), color=SU, alpha=0.85)
h.axvline(wd.median(), color=BAD, lw=2.2, ls=(0, (4, 3))); h.axvline(e.median(), color=INK, lw=1.5)
h.annotate(f"typical glacier width {wd.median():.1f} km", (wd.median(), 31), (4.2, 29), color=BAD, fontsize=10.5, va="center", arrowprops=dict(arrowstyle="-", color=BAD, lw=0.8))
h.annotate(f"median error {e.median():.1f} km", (e.median(), 22), (4.2, 21), color=INK, fontsize=10.5, va="center", arrowprops=dict(arrowstyle="-", color=INK, lw=0.8))
h.set_xlabel("location error (km; last bar = 10 km or more)", fontsize=11); h.set_ylabel("events", fontsize=11); h.tick_params(labelsize=10)
h.grid(axis="y", color=GRID); h.set_axisbelow(True)
h.set_title("Error is about twice a glacier's width", loc="left", fontsize=13, fontweight="bold", color=INK)

c = fig.add_axes([0.55, 0.16, 0.40, 0.25])
U = [("glacier", f"glacier\n({BM['glacier']['units']} on the map)"), ("side", "side of the\nmountain (6)"), ("basin", "river\nbasin (5)")]
for i, (k, lab) in enumerate(U):
    v = BM[k]; s, n = v["same"], v["neighbour"] or 0
    c.barh(i, s, 0.55, color=OK); c.barh(i, n, 0.55, left=s, color=NEXT); c.barh(i, 1 - s - n, 0.55, left=s + n, color=FAR if v["neighbour"] is not None else "#d9d7d0")
    c.text(s / 2, i, f"{100 * s:.0f}%", color="white", fontsize=11, fontweight="bold", ha="center", va="center")
    if n: c.text(s + n / 2, i, f"{100 * n:.0f}%", color=INK, fontsize=10.5, ha="center", va="center")
    c.plot([v["chance"]] * 2, [i - 0.36, i + 0.36], color=INK, lw=2.2)
c.set_yticks(range(3), [u[1] for u in U], fontsize=10.5); c.invert_yaxis(); c.set_xlim(0, 1)
c.xaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); c.tick_params(axis="x", labelsize=10)
c.set_title(f"Same unit as PNSN? ({BM['n_flank']} events)", loc="left", fontsize=13, fontweight="bold", color=INK)
c.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OK, label="same"), plt.Rectangle((0, 0), 1, 1, color=NEXT, label="next one"),
                  plt.Rectangle((0, 0), 1, 1, color=FAR, label="farther"), plt.Rectangle((0, 0), 1, 1, color="#d9d7d0", label="other glacier"),
                  Line2D([], [], color=INK, lw=2.2, label="random guess")],
         loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=5, frameon=False, fontsize=9.5, handlelength=1.1, columnspacing=1.0)
foot(fig, "Ours = catalog location (onset median); PNSN su not pinned to a station, mostly 2011–20; map and bars: the 151 PNSN puts 1.5–9 km out. Basins = glaciers grouped\n"
          "by river (src/trends/basins.py). Guess = our labels shuffled across events. Glacier width = area / length of the 14 largest NPS 2021 outlines.")
fig.savefig(f"{OUT}/2_resolution.png"); plt.close(fig)
