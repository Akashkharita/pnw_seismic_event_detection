exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch12_head.py").read())
import sys; sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/dem"); import dem
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
SUM = (46.85194, -121.76009); coslat = np.cos(np.radians(SUM[0]))
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A strong seasonal cycle", "Events per day in each month, as a multiple of that year's average (so network growth cancels), 2010–25")
x = np.arange(1, 13)
# left: all events, median year + spread between years
a = fig.add_axes([0.07, 0.19, 0.27, 0.48])
for lab, col in (("su", SU), ("eq", EQ)):
    r = rel_cycle(c[c.label == lab]); med = r.median(); q1, q3 = r.quantile(0.25), r.quantile(0.75)
    a.fill_between(x, q1, q3, color=col, alpha=0.15, lw=0); a.plot(x, med, color=col, lw=2.8, marker="o")
a.axhline(1, color=INK2, lw=1); a.set_xticks(x, MON); a.set_ylabel("rate / yearly mean"); a.grid(axis="y", color=GRID); a.set_axisbelow(True)
fig.text(0.065, 0.79, "All events", fontsize=13, fontweight="bold", color=INK, va="bottom")
h = [Line2D([], [], color=SU, lw=2.8, marker="o", label="surface events (typical year)"), Line2D([], [], color=EQ, lw=2.8, marker="o", label="earthquakes (typical year)"),
     Patch(color=INK2, alpha=0.18, lw=0, label="shaded: range of the middle 8 of 16 years")]
fig.legend(handles=h, loc="upper left", bbox_to_anchor=(0.06, 0.785), frameon=False, fontsize=10.5, handlelength=1.8, labelspacing=0.35)
# middle: map of the three distance rings with the located surface events
s = c[(c.label == "su") & c.y.between(2021, 2025) & c.d_summit_km.notna()].copy()
s["ex"] = (s.lon - SUM[1]) * 111.32 * coslat; s["ny"] = (s.lat - SUM[0]) * 110.57
rings = [("summit (< 2 km)", 0, 2, INK), ("upper (2–5 km)", 2, 5, SU), ("glacier snouts (5–10 km)", 5, 10, GOOD)]
R = 11; m = fig.add_axes([0.41, 0.19, 0.27, 0.27 * 12.8 / 7.2])
dla, dlo = R / 110.57, R / (111.32 * coslat)
g = dem.grid(SUM[0] - dla, SUM[0] + dla, SUM[1] - dlo, SUM[1] + dlo, 12); g = np.where(g < 0, 0, g)
m.imshow(LightSource(azdeg=315, altdeg=40).hillshade(g, vert_exag=1), cmap="Greys_r", extent=(-R, R, -R, R), vmin=-1.2, vmax=1.3, origin="upper", zorder=0, alpha=0.55)
for nm, r0, r1, col in rings:
    q = s[s.d_summit_km.between(r0, r1, inclusive="left")]; q = q.sample(min(len(q), 12000), random_state=0)
    m.scatter(q.ex, q.ny, s=1.2, color=col, alpha=0.25, lw=0, zorder=2, rasterized=True)
    m.add_patch(plt.Circle((0, 0), r1, fill=False, ec=col, lw=2, zorder=3))
m.plot(0, 0, marker=(5, 1, 0), ms=11, color=AMB, mec=INK, mew=0.6, zorder=6)
for r1, t, col in ((2, "2 km", INK), (5, "5 km", SU), (10, "10 km", GOOD)):
    m.text(r1 * 0.71 + 0.2, -r1 * 0.71 - 0.2, t, fontsize=10, color=col, fontweight="bold", ha="left", va="top", zorder=7,
           bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
m.set_xlim(-R, R); m.set_ylim(-R, R); m.set_aspect("equal"); m.set_xticks([-10, -5, 0, 5, 10]); m.set_yticks([-10, -5, 0, 5, 10]); m.tick_params(labelsize=9); m.set_xlabel("km east of summit", fontsize=10); m.set_ylabel("km north", fontsize=10)
fig.text(0.41, 0.79, "Where the three rings are", fontsize=13, fontweight="bold", color=INK, va="bottom")
fig.text(0.41, 0.785, "dots: located surface events 2021–25 (sample)", fontsize=10.5, color=INK2, va="top")
# right: cycle per ring
b = fig.add_axes([0.72, 0.19, 0.26, 0.48])
for nm, r0, r1, col in rings:
    r = rel_cycle(s[s.d_summit_km.between(r0, r1)]); b.plot(x, r.median(), color=col, lw=2.6, marker="o", label=nm)
b.axhline(1, color=INK2, lw=1); b.set_xticks(x, MON); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
fig.text(0.72, 0.79, "Surface events by ring, 2021–25", fontsize=13, fontweight="bold", color=INK, va="bottom")
fig.legend(handles=[Line2D([], [], color=col, lw=2.6, marker="o", label=nm) for nm, _, _, col in rings], loc="upper left", bbox_to_anchor=(0.715, 0.785),
           frameon=False, fontsize=10.5, handlelength=1.8, labelspacing=0.35)
fig.text(0.04, 0.092, "Surface events: lowest in July, highest in October and March. Summit peaks in March (snow), glacier snouts in September–October.\n"
         "Earthquakes: different shape and a much wider spread between years (swarms).", fontsize=12, color=INK, va="top", linespacing=1.4)
foot(fig, "Final catalog (labels su/eq; catalog locations). Rings as in src/trends/snout_events.py. Hillshade: AWS terrarium tiles.")
fig.savefig(f"{OUT}/1_cycle.png"); plt.close(fig)
