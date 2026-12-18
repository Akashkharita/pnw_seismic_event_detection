# ---------- 1: methods (figure-first, one real event) ----------
EV, DAY = "v2_873042", "2021-03-06"
dd = f"/data/wsd01/ak287/locate/days/{DAY}"
lr = pd.read_csv(f"{dd}/locations.csv").set_index("id").loc[EV]
et = pd.read_csv(f"{dd}/env_times.csv"); et = et[et.id == EV].assign(ns=lambda d: d.net + "." + d.sta).set_index("ns")
cd = pd.read_csv(f"{dd}/cand.csv"); cd = cd[(cd.id == EV) & cd.best & cd.t.between(-10, 40)].assign(ns=lambda d: d.net + "." + d.sta).set_index("ns")
z = np.load(f"{dd}/env.npz"); envs = {k.split("|")[1]: (float(k.split("|")[2]), z[k]) for k in z if k.startswith(EV + "|")}
crow = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", filters=[("id", "==", EV)]).iloc[0]
km = lambda la, lo: ((lo - SUMMIT[1]) * 111.2 * coslat, (la - SUMMIT[0]) * 111.2)
cx, cy = km(crow.lat, crow.lon)
dist = {ns: np.hypot(*np.subtract(km(*STATIONS[ns][:2]), (cx, cy))) for ns in envs}
show = sorted(envs, key=dist.get)[:9]

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How an event gets its location", f"One real surface event ({DAY}): three ways to time the arrivals → three locations → the catalog keeps the middle")
# left: envelopes with onset ticks
a = fig.add_axes([0.1, 0.2, 0.36, 0.5])
for k, ns in enumerate(show):
    off, e = envs[ns]; t = off + np.arange(len(e)) / 5.0; m = (t >= -8) & (t <= 40)
    y0 = len(show) - 1 - k; a.fill_between(t[m], y0, y0 + 0.85 * e[m] / e[m].max(), color="#d9d8d2", lw=0)
    a.plot(t[m], y0 + 0.85 * e[m] / e[m].max(), color=INK2, lw=1)
    a.text(-8.6, y0 + 0.3, f"{ns.split('.')[1]}  {dist[ns]:.0f} km", ha="right", va="center", fontsize=11, color=INK2)
    if ns in cd.index: a.plot([cd.loc[ns, "t"]] * 2, [y0 - 0.05, y0 + 0.9], color=MC["a4"], lw=3, solid_capstyle="round")
    if ns in et.index: a.plot([et.loc[ns, "t_env_onset"]] * 2, [y0 - 0.05, y0 + 0.9], color=MC["env_onset"], lw=3, solid_capstyle="round")
a.set_xlim(-8, 40); a.set_ylim(-0.3, len(show)); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("seconds", fontsize=12)
fig.text(0.1, 0.79, "Envelopes, nearest station on top", fontsize=13.5, color=INK, fontweight="bold", va="bottom")
lx = 0.1
for t1, col in [("a4 picker onset", MC["a4"]), ("envelope onset", MC["env_onset"])]:
    fig.text(lx, 0.735, "▍" + t1, fontsize=11.5, color=col, fontweight="bold", va="bottom"); lx += 0.012 * len(t1) * 0.85 + 0.03
# middle: station map
m1 = fig.add_axes([0.53, 0.2, 0.2, 0.5])
for ns in envs:
    x, y = km(*STATIONS[ns][:2]); m1.plot(x, y, "^", ms=9, color=INK2, mec="white")
m1.plot(0, 0, marker=(5, 1, 0), ms=13, color=AMB); m1.text(-3.5, 3, "summit", fontsize=10.5, color=AMB, ha="right")
m1.add_patch(plt.Rectangle((cx - 2, cy - 2), 4, 4, fill=False, ec=INK, lw=1.4))
m1.set_aspect("equal"); m1.set_xlim(-22, 18); m1.set_ylim(-20, 24); m1.tick_params(labelsize=10); m1.set_xlabel("km east", fontsize=11); m1.set_ylabel("km north", fontsize=11)
fig.text(0.53, 0.79, f"{len(envs)} stations recorded it", fontsize=13.5, color=INK, fontweight="bold", va="bottom")
# right: zoom with method dots
m2 = fig.add_axes([0.77, 0.2, 0.2, 0.5])
pts = {"a4": (lr.a4_lat, lr.a4_lon), "env_onset": (lr.env_onset_lat, lr.env_onset_lon), "enveloc": (lr.enveloc_lat, lr.enveloc_lon)}
m2.add_patch(plt.Circle((cx, cy), crow.u90_km, fill=True, color="#eaf1fb", ec=SU, ls="--", lw=1.5))
for k, (la, lo) in pts.items():
    x, y = km(la, lo)
    if k == "a4": m2.plot(x, y, "o", ms=30, mfc="none", mec=MC[k], mew=3.5, zorder=3)
    else: m2.plot(x, y, "o", ms=16, color=MC[k], mec="white", mew=2, zorder=3)
m2.plot(cx, cy, "*", ms=22, color=INK, mec="white", mew=1.5, zorder=4)
m2.annotate("catalog location", (cx, cy), (cx + 0.2, cy + 1.6), fontsize=12, fontweight="bold", color=INK, ha="center", arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.5, shrinkB=12))
m2.text(cx - 0.3, cy - crow.u90_km - 0.18, f"90% radius {crow.u90_km:.1f} km", ha="center", va="top", fontsize=10.5, color=SU)
from matplotlib.lines import Line2D
for k2, (t1, col, mk) in enumerate([("a4 picker", MC["a4"], "◯"), ("envelope onset", MC["env_onset"], "●"), ("ENVELOC (shape match)", MC["enveloc"], "●")]):
    fig.text(0.77, 0.745 - 0.033 * k2, mk + " " + t1, fontsize=11, color=col, fontweight="bold", va="bottom")
m2.set_aspect("equal"); m2.set_xlim(cx - 2.2, cx + 2.2); m2.set_ylim(cy - 2.2, cy + 2.2); m2.tick_params(labelsize=10); m2.set_xlabel("km east", fontsize=11)
fig.text(0.77, 0.79, "Zoom into the box", fontsize=13.5, color=INK, fontweight="bold", va="bottom")
fig.text(0.04, 0.085, "Each method gives a location.  Catalog = the middle value (median), east and north separately.", fontsize=12, color=INK, va="bottom")
fig.text(0.04, 0.05, f"If only 1 or 2 methods work, it uses those.  1 method {pc(nm.get(1,0)/nm.sum())} · 2 methods {pc(nm.get(2,0)/nm.sum())} · 3 methods {pc(nm.get(3,0)/nm.sum())} of located events", fontsize=10.5, color=INK2, va="bottom")
foot(fig, "AmpLoc (amplitude) was tested but not used: it also 'locates' noise and was less accurate on PNSN reference events.  src/locate (extract.py, xcor.py, locate.py).")
fig.savefig(f"{OUT}/1_methods.png"); plt.close(fig)
