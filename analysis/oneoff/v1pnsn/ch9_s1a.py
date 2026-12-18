exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch9_head.py").read())
P = pd.read_parquet("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/mag/cal_rows.parquet")
cc = pd.read_csv("/data/wsd01/ak287/validate/matches_comcat.csv", low_memory=False)
cc = cc[(cc.type == "earthquake") & cc.cat_id.notna()].drop_duplicates("cat_id")
n0, n1 = len(cc), (cc.magType == "ml").sum(); e = cc[cc.cat_id.isin(P.id)].copy(); n2 = len(e)
e["yr"] = pd.to_datetime(e.time, format="ISO8601").dt.year
nr = P.groupby("id").size()
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The calibration earthquakes", f"Where the {n2:,} come from: PNSN/USGS earthquakes that our catalog also detected")
# A funnel
a = fig.add_axes([0.06, 0.45, 0.28, 0.27])
fig.text(0.04, 0.77, "Selection", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
labs = ["in ComCat and in our catalog", "magnitude type ML (local)", "within 40 km of the summit"]
for i, (v, l) in enumerate(zip([n0, n1, n2], labs)):
    a.barh(2 - i, v, color=COL["eq"] if i == 2 else "#f2c4a8", height=0.45); a.text(v + 250, 2 - i, f"{v:,}", va="center", fontsize=12, fontweight="bold" if i == 2 else "normal")
    a.text(0, 2 - i + 0.27, l, fontsize=10.5, color=INK2, va="bottom")
a.set_xlim(0, 16000); a.set_ylim(-0.5, 2.9); a.axis("off")
fig.text(0.06, 0.36, f"each heard by 1–{nr.max()} of our stations\n(SNR ≥ 10 dB, median {nr.median():.0f})\n→ {len(P):,} readings", fontsize=11.5, color=INK, va="top", linespacing=1.4)
# B map
m = fig.add_axes([0.42, 0.18, 0.24, 0.54])
fig.text(0.42, 0.77, "Where", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
x = (e.longitude - SUMMIT_LON) * 111.32 * np.cos(np.radians(46.853)) if False else (e.longitude + 121.7603) * 111.32 * np.cos(np.radians(46.853)); y = (e.latitude - 46.853) * 110.57
m.scatter(x, y, s=3, color=COL["eq"], alpha=0.35, lw=0)
m.add_patch(plt.Circle((0, 0), 40, fill=False, ec=INK2, ls="--", lw=1.2)); m.plot(0, 0, marker=(5, 1, 0), ms=14, color=AMB)
m.text(0, 41.5, "40 km", ha="center", fontsize=10, color=INK2); m.set_aspect("equal"); m.set_xlim(-44, 44); m.set_ylim(-44, 46)
m.set_xlabel("km east of summit", fontsize=10.5); m.set_ylabel("km north", fontsize=10.5); m.tick_params(labelsize=9.5)
fig.text(0.43, 0.075, f"half within {e.dist.median():.1f} km of the summit;  depth median {e.depth.median():.1f} km", fontsize=10.5, color=INK)
# C magnitude
h = fig.add_axes([0.73, 0.5, 0.24, 0.2])
fig.text(0.71, 0.77, "How big", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
h.hist(e.mag, bins=np.arange(-0.5, 3.1, 0.1), color=COL["eq"], lw=0); h.axvline(e.mag.median(), color=INK, lw=1.5, ls="--")
h.text(e.mag.median() + 0.08, h.get_ylim()[1] * 0.85, f"median {e.mag.median():.1f}", fontsize=10.5)
h.set_yticks([]); h.spines["left"].set_visible(False); h.tick_params(labelsize=9.5); h.set_xlabel("ComCat ML", fontsize=10.5)
h.text(1.0, 0.45, f"range {e.mag.min():.1f} to {e.mag.max():.1f}\n{(e.mag.between(0, 1)).mean():.0%} between 0 and 1", transform=h.transAxes, ha="right", fontsize=10, color=INK2)
# D per year
yb = fig.add_axes([0.73, 0.18, 0.24, 0.2])
fig.text(0.71, 0.405, "When", fontsize=13.5, fontweight="bold", color=INK, va="bottom")
yc = e.yr.value_counts().sort_index(); yb.bar(yc.index, yc.values, color=COL["eq"], width=0.75)
yb.text(2025, yc[2025] * 0.92, "2025\nswarm", ha="right", fontsize=9, color=INK2, va="top"); yb.set_xticks([2010, 2015, 2020, 2025]); yb.tick_params(labelsize=9.5)
yb.set_yticks([]); yb.spines["left"].set_visible(False)
yb.text(0.02, 0.85, f"{yc.min()}–{yc.drop(2025).max()} per year", transform=yb.transAxes, fontsize=10, color=INK2)
foot(fig, "ComCat matches: /data/wsd01/ak287/validate/matches_comcat.csv (distance = epicentre to summit). Readings: peak 1–20 Hz vertical velocity at our stations.")
fig.savefig(f"{OUT}/1a_calibration_quakes.png"); plt.close(fig)
