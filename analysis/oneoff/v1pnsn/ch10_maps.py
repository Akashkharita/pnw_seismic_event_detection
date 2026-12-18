exec(open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/ch10_head.py").read())
import sys; sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/dem"); import dem
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain"); from pick_summit import STATIONS
from matplotlib.colors import LightSource
from matplotlib.lines import Line2D
V = "/data/wsd01/ak287/validate"; SUM = (46.853, -121.7603); coslat = np.cos(np.radians(SUM[0]))
km = lambda la, lo: ((np.asarray(lo) - SUM[1]) * 111.32 * coslat, (np.asarray(la) - SUM[0]) * 110.57)
lab = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label"]).set_index("id").label
sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn"); import pnsn_match
m = pnsn_match.load(); m = m[m.lat.notna()].copy(); m["x"], m["y"] = km(m.lat, m.lon)
es = pd.read_csv(f"{V}/matches_esec.csv", low_memory=False); es["final"] = es.cat_id.map(lab).fillna("missed"); es["x"], es["y"] = km(es.latitude, es.longitude)
net = [k for k, v in STATIONS.items() if np.hypot(*km(v[0], v[1])) <= 22.5]
def base(ax, R, z):
    dla, dlo = R / 110.57, R / (111.32 * coslat)
    g = dem.grid(SUM[0] - dla, SUM[0] + dla, SUM[1] - dlo, SUM[1] + dlo, z); g = np.where(g < 0, 0, g)
    hs = LightSource(azdeg=315, altdeg=40).hillshade(g, vert_exag=2 if R > 40 else 1)
    ax.imshow(hs, cmap="Greys_r", extent=(-R, R, -R, R), vmin=-1.2, vmax=1.3, origin="upper", zorder=0, alpha=0.55)
    ax.add_patch(plt.Circle((0, 0), 22, fill=False, ec=INK, ls="--", lw=1, zorder=2))
    for k in net:
        sx, sy = km(*STATIONS[k][:2]); ax.plot(sx, sy, "^", ms=5 if R > 40 else 7, color="white", mec=INK, mew=0.8, zorder=3)
    ax.plot(0, 0, marker=(5, 1, 0), ms=10, color=AMB, mec=INK, mew=0.5, zorder=6)
    ax.set_xlim(-R, R); ax.set_ylim(-R, R); ax.set_aspect("equal"); ax.tick_params(labelsize=9)
    ax.set_xlabel("km east", fontsize=10)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Where the PNSN events are, found or not", "PNSN analyst events 2010–25 in the Rainier region: coloured dot = found by our catalog, black × = not found")
panels = [("eq", "Earthquakes (≤ 75 km)", 78, 9), ("px", "Explosions (20–100 km)", 103, 9), ("su", "Surface events (≤ 20 km)", 22, 11)]
for k, (et, title, R, z) in enumerate(panels):
    ax = fig.add_axes([0.055 + k * 0.32, 0.13, 0.275, 0.58]); base(ax, R, z)
    d = m[m.etype == et]; f = d[d.final != "missed"]; mi = d[d.final == "missed"]
    s = 4 if et == "eq" else 9
    ax.scatter(f.x, f.y, s=s, color=COL[et], alpha=0.55, lw=0, zorder=4)
    ax.scatter(mi.x, mi.y, s=s * 1.6, marker="x", color=INK, lw=0.7, alpha=0.75, zorder=5)
    if et == "su":
        for _, r_ in es.iterrows():
            ax.plot(r_.x, r_.y, "*", ms=13, color=COL["px"] if r_.final != "missed" else "white", mec=INK, mew=1, zorder=7)
    fd = (d.final != "missed").mean()
    fig.text(0.055 + k * 0.32, 0.77, title, fontsize=13.5, fontweight="bold", color=COL[et], va="bottom")
    rr = np.hypot(d.x, d.y); fin = (d.final[rr <= 22] != "missed").mean(); fout = (d.final[rr > 22] != "missed").mean()
    sub = f"{len(d):,} events · {fd:.0%} found" + (f"\ninside 22 km {fin:.0%} found, outside {fout:.0%}" if et == "eq" else "")
    fig.text(0.055 + k * 0.32, 0.758, sub, fontsize=10.5, color=INK2, va="top", linespacing=1.4)
    if k == 0: ax.set_ylabel("km north", fontsize=10)
fig.legend(handles=[Line2D([], [], marker="o", ls="", color=INK2, ms=6, label="found"), Line2D([], [], marker="x", ls="", color=INK, ms=7, label="not found"),
                    Line2D([], [], marker="^", ls="", color="white", mec=INK, ms=8, label="our stations"), Line2D([], [], ls="--", color=INK, label="22 km"),
                    Line2D([], [], marker="*", ls="", color=COL["px"], mec=INK, ms=12, label="ESEC found"), Line2D([], [], marker="*", ls="", color="white", mec=INK, ms=12, label="ESEC missed")],
           loc="lower center", ncol=6, frameon=False, fontsize=10.5, bbox_to_anchor=(0.5, 0.035))
foot(fig, "Matched within −15..+30 s; shares are raw (a chance match is possible for ~15–20% of events). Each panel has its own scale. Hillshade: AWS terrain tiles.")
fig.savefig(f"{OUT}/1h_check_maps.png"); plt.close(fig)
print(m.groupby("etype").size().to_dict())
