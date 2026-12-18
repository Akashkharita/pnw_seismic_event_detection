# Station selection slide: map (20 km, groups, road, proposed set) + years installed + night noise.
import json, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/stations"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
CORE, ADD, BAD, DUP, AMB = "#0b0b0b", "#2a78d6", "#d03b3b", "#b9b7ae", "#eda100"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
S = pd.read_csv("/data/wsd01/ak287/stations/station_table.csv", parse_dates=["start", "end"])
CORE_SET = ["STAR", "RCM", "RCS", "OBSR", "RER", "PANH", "LON", "FMW"]           # LON per Wes Thelen (detection rerun on HH from mid-2019)           # 2010-2025, one per group
ADD_SET = ["MILD", "PARA", "COPP", "GNOB", "PR05", "RUSH", "PR04", "OPCH", "LONR"]  # one per group, < 20 km, not road
def status(r):
    if r.Station in CORE_SET: return "core"
    if r.Station in ADD_SET: return "add"
    if r.road: return "road"
    if r.d_km > 20: return "far"
    if not r.open: return "closed"
    return "dup"
S["proposal"] = S.apply(status, axis=1)
S.to_csv(f"{OUT}/station_table.csv", index=False)
s = open(f"{R0}/dashboard/rainier_atlas.html").read()
G = json.loads(re.search(r'id="d-json">(.*?)</script>', s, re.S).group(1))["geo"]; SL, SO = G["summit"]; WORLD = 256 * 2 ** G["z"]
mx = lambda lon: (np.asarray(lon, float) + 180) / 360 * WORLD - G["x0"] * 256
def my(lat):
    r = np.radians(np.asarray(lat, float)); return (1 - np.log(np.tan(r) + 1 / np.cos(r)) / np.pi) / 2 * WORLD - G["y0"] * 256
BASE = Image.open(f"{R0}/dashboard/web/basemap_light.jpg").convert("L"); KMPX = 156543.03 * np.cos(np.radians(SL)) / 2 ** G["z"] / 1000
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
fig.text(0.035, 0.955, "STATION SELECTION", fontsize=12, color=AMB, fontweight="bold", va="top")
fig.text(0.035, 0.918, "A uniform network within 20 km: one station per group, no road sites", fontsize=22, fontweight="bold", color=INK, va="top")
fig.text(0.035, 0.862, "8 sites cover all of 2010–2025 and already ring the summit; 9 newer sites can be added for later years", fontsize=13.5, color=INK2, va="top")
ax = fig.add_axes([0.02, 0.1, 0.39, 0.69]); cx, cy = float(mx(SO)), float(my(SL)); r = 24 / KMPX
ax.imshow(BASE, cmap="gray", vmin=-60, vmax=330, extent=(0, BASE.width, BASE.height, 0), interpolation="bilinear")
ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy + r, cy - r); ax.set_xticks([]); ax.set_yticks([])
for k in (10, 20):
    ax.add_patch(plt.Circle((cx, cy), k / KMPX, fill=False, ls=(0, (4, 3)), lw=1.2 if k == 20 else 0.8, color=INK2, zorder=3))
    ax.text(cx + 4, cy - k / KMPX - 5, f"{k} km", fontsize=10, color=INK, zorder=6)
ax.plot(cx, cy, "+", ms=13, mew=2, color=INK, zorder=6)
sty = dict(core=dict(marker="v", s=110, c=CORE, edgecolors="white"), add=dict(marker="v", s=95, c=ADD, edgecolors="white"),
           road=dict(marker="X", s=80, c=BAD, edgecolors="white"), dup=dict(marker="v", s=55, c=DUP, edgecolors=INK2),
           far=dict(marker="v", s=40, c="white", edgecolors=MUTED), closed=dict(marker="v", s=40, c="white", edgecolors=MUTED))
done = set()
for r_ in S.itertuples():
    key = (round(r_.lat, 3), round(r_.lon, 3))
    ax.scatter(mx(r_.lon), my(r_.lat), linewidths=1, zorder=5 if r_.proposal in ("core", "add") else 4, clip_on=True, **sty[r_.proposal])
    if key in done and r_.proposal not in ("core", "add"): continue
    done.add(key)
    col = {"core": INK, "add": ADD, "road": BAD}.get(r_.proposal, MUTED)
    ax.text(mx(r_.lon) + 8, my(r_.lat) - 5, r_.Station, fontsize=8.5, color=col, fontweight="bold" if r_.proposal in ("core", "add") else "normal",
            zorder=7, clip_on=True, bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.65))
ax.legend(handles=[Line2D([], [], ls="", **{k: v for k, v in dict(marker="v", color=CORE, mec="white", ms=10).items()}, label="core: 2010–2025 (8)"),
                   Line2D([], [], ls="", marker="v", color=ADD, mec="white", ms=9, label="add for later years (9)"),
                   Line2D([], [], ls="", marker="v", color=DUP, mec=INK2, ms=7, label="drop: same group as a kept site"),
                   Line2D([], [], ls="", marker="X", color=BAD, mec="white", ms=8, label="drop: road site"),
                   Line2D([], [], ls="", marker="v", color="white", mec=MUTED, ms=7, label="drop: > 20 km or closed")],
          loc="lower left", fontsize=9.5, framealpha=0.92, edgecolor="none")
ax.set_title("Stations within 25 km (group = all pairs < 3 km apart)", loc="left", fontsize=11.5, fontweight="bold", color=INK)
# right: years + noise, stations within 20 km sorted by azimuth
T = S[(S.d_km <= 20.5)].sort_values("az").reset_index(drop=True)
b = fig.add_axes([0.575, 0.15, 0.25, 0.66]); n = fig.add_axes([0.845, 0.15, 0.13, 0.66], sharey=b)
for i, r_ in T.iterrows():
    col = {"core": CORE, "add": ADD, "road": BAD}.get(r_.proposal, DUP)
    s0 = max(r_.start, pd.Timestamp("2010-01-01", tz="UTC")); e0 = min(r_.end, pd.Timestamp("2026-11-20", tz="UTC"))
    b.barh(i, (e0 - s0).days / 365.25, left=s0.year + s0.dayofyear / 365.25, height=0.62, color=col)
    b.text(2009.7, i, f"{r_.Station} {r_.az:.0f}° {r_.d_km:.0f} km", ha="right", va="center", fontsize=8.5, color=INK if r_.proposal in ("core", "add") else MUTED)
    n.barh(i, r_.b3_8_night + 185, left=-185, height=0.62, color=col)
b.set_xlim(2010, 2026.9); b.set_yticks([]); b.invert_yaxis(); b.spines["left"].set_visible(False); b.tick_params(labelsize=9.5)
b.set_xticks([2010, 2014, 2018, 2022, 2026]); b.grid(axis="x", color=GRID, lw=0.6); b.set_axisbelow(True)
b.set_title("Years with data (sorted by azimuth)", loc="left", fontsize=11.5, fontweight="bold", color=INK)
n.set_xlim(-185, -145); n.tick_params(labelsize=9.5, labelleft=False); n.spines["left"].set_visible(False); n.grid(axis="x", color=GRID, lw=0.6); n.set_axisbelow(True)
n.set_xlabel("dB re (m/s)²/Hz", fontsize=9.5); n.set_title("Night noise, 3–8 Hz", loc="left", fontsize=11.5, fontweight="bold", color=INK)
fig.text(0.035, 0.012, "Noise: median of ~25 night windows (03–04 local, 10 min) over each station's life (Welch PSD, vertical, m/s); summit sites read high partly from frequent small events.\n"
         "Same-site pairs count once (LO2/LON: LON kept, per Wes Thelen). Road sites per Wes Thelen; ELBE, TRON, GRWR are already beyond 25 km.",
         fontsize=9.5, color=MUTED, va="bottom", linespacing=1.35)
fig.savefig(f"{OUT}/1_station_selection.png"); plt.close(fig)
print(S[["Station", "d_km", "az", "years", "proposal"]].sort_values(["proposal", "az"]).to_string())
