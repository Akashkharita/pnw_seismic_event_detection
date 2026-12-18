import json, re, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image
OUT = "/home/ak287/pnw_seismic_event_detection/dashboard/book/figures/v1_locations"
SP = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
ENV, AMP, PNSN, SU, PX = "#2a78d6", "#eb6834", "#0b0b0b", "#2a78d6", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
                     "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s):
    fig.text(0.04, 0.94, t, fontsize=24, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.875, s, fontsize=15, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.025, t, fontsize=11.5, color=MUTED, va="bottom")
pc = lambda v: f"{100 * v:.0f}%"
s = open("/home/ak287/pnw_seismic_event_detection/dashboard/rainier_atlas.html").read()
J = json.loads(re.search(r'id="d-json">(.*?)</script>', s, re.S).group(1)); G = J["geo"]; ST = J["S"]; S = J["stats"]
CHK = json.loads(re.search(r'id="d-chk">(.*?)</script>', s, re.S).group(1))
B = pd.read_parquet("v1_blob.parquet"); X = pd.read_csv("v1_ref_errors.csv")
SL, SO = G["summit"]; WORLD = 256 * 2 ** G["z"]
mx = lambda lon: (np.asarray(lon) + 180) / 360 * WORLD - G["x0"] * 256
def my(lat):
    r = np.radians(np.asarray(lat)); return (1 - np.log(np.tan(r) + 1 / np.cos(r)) / np.pi) / 2 * WORLD - G["y0"] * 256
base = Image.open("/home/ak287/pnw_seismic_event_detection/dashboard/web/basemap_light.jpg").convert("L")
kmpx = 156543.03 * np.cos(np.radians(SL)) / 2 ** G["z"] / 1000
def basemap(ax, half_km=22):
    cx, cy = float(mx(SO)), float(my(SL)); r = half_km / kmpx
    ax.imshow(base, cmap="gray", vmin=-60, vmax=330, extent=(0, base.width, base.height, 0), interpolation="bilinear")
    ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy + r, cy - r); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(AX)
    return cx, cy
def stations(ax):
    nd = np.array(ST["ndet"]); ok = nd > 0
    ax.scatter(mx(np.array(ST["lon"])[ok]), my(np.array(ST["lat"])[ok]), marker="v", s=55, c=INK, edgecolors="#ffffff", linewidths=0.8, zorder=5)
def rings(ax, cx, cy, kms=(5, 10, 20)):
    for k in kms:
        ax.add_patch(plt.Circle((cx, cy), k / kmpx, fill=False, ls=(0, (4, 3)), lw=1, color=INK2, zorder=4))
        ax.text(cx + 3, cy - k / kmpx - 6, f"{k} km", fontsize=11, color=INK, zorder=6)
    ax.plot(cx, cy, marker="+", ms=14, mew=2, color=INK, zorder=6)

# ---------- L1: where ENVELOC put the surface events ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
su = B[B.c == 0]
head(fig, "v1 ENVELOC puts most surface events on the volcano", f"{len(su):,} located surface events (v1), 2010–2025")
ax = fig.add_axes([0.04, 0.09, 0.44, 0.73]); cx, cy = basemap(ax)
hb = ax.hexbin(mx(su.elon), my(su.elat), gridsize=90, bins="log", cmap=matplotlib.colors.LinearSegmentedColormap.from_list("b", ["#cde2fb", "#5598e7", "#1c5cab", "#0d366b"]), mincnt=3, alpha=0.85, linewidths=0, zorder=3)
stations(ax); rings(ax, cx, cy)
cb = fig.add_axes([0.06, 0.155, 0.15, 0.018]); c = fig.colorbar(hb, cax=cb, orientation="horizontal"); c.ax.set_title("events per cell", fontsize=11, color=INK); c.ax.tick_params(labelsize=10)
b = fig.add_axes([0.57, 0.17, 0.39, 0.6])
d = su.d_env.clip(upper=30); h, e = np.histogram(d, bins=np.arange(0, 30.5, 1))
b.bar(e[:-1] + 0.5, h, width=0.85, color=SU)
med = float(su.d_env.median()); w5 = float((su.d_env <= 5).mean())
b.axvline(med, color=INK, lw=1.5, ls=(0, (4, 3))); b.text(med + 0.6, h.max() * 0.95, f"median {med:.1f} km", fontsize=13.5, color=INK)
b.text(12, h.max() * 0.6, f"{pc(w5)} within 5 km\nof the summit", fontsize=17, color=SU, fontweight="bold")
b.set_xlabel("distance from the summit (km)"); b.set_ylabel("located surface events"); b.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k")
b.set_xlim(0, 30)
foot(fig, "Map: stations (▼), rings at 5, 10 and 20 km from the summit (+); cells with fewer than 3 events left blank.\nLast bar holds everything beyond 29 km.")
fig.savefig(f"{OUT}/1_envloc_map.png"); plt.close(fig)

# ---------- L2: why so few ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
W_ = CHK["why"]
head(fig, f"Why only {pc(W_['located']['su'])} of v1 surface events got an ENVELOC location", "Most events are seen by 3–4 stations, and v1 dropped any station with a gap or a weak signal")
a = fig.add_axes([0.04, 0.66, 0.92, 0.17]); a.axis("off"); a.set_xlim(0, 100); a.set_ylim(0, 10)
steps = ["stations that\ndetected the event", "drop a station with\nany data gap", "drop a station whose\npeak < 5 × its median", "3 or more\nstations left?", "ENVELOC\ngrid search"]
for i, t in enumerate(steps):
    x0 = 1 + i * 20
    a.add_patch(plt.Rectangle((x0, 2), 16, 6.5, fc="#f3f2ee" if i < 3 else ("#fde7dd" if i == 3 else "#cde2fb"), ec=AX, lw=1.2))
    a.text(x0 + 8, 5.25, t, ha="center", va="center", fontsize=12.5, color=INK)
    if i < 4: a.annotate("", xy=(x0 + 19.5, 5.25), xytext=(x0 + 16.3, 5.25), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.6))
a.text(69, 0.3, f"{pc(W_['fail_su']['lt3'])} of failed su stop here", ha="center", fontsize=12, color="#c0471c", fontweight="bold")
a.text(89, 0.3, f"{pc(1 - W_['fail_su']['lt3'])} fail here", ha="center", fontsize=12, color=INK2)
labs = ["3", "4", "5", "6", "7", "8+"]; x = np.arange(6)
b1 = fig.add_axes([0.07, 0.18, 0.4, 0.38]); b2 = fig.add_axes([0.57, 0.18, 0.4, 0.38])
b1.bar(x, W_["nsta_share"]["su"], 0.7, color=MUTED); b1.bar(x[:2], W_["nsta_share"]["su"][:2], 0.7, color=SU)
for i, v in enumerate(W_["nsta_share"]["su"]): b1.text(i, v + 0.008, pc(v), ha="center", fontsize=12.5, color=INK)
b1.set_xticks(x, labs); b1.set_xlabel("stations that detected the event"); b1.yaxis.set_major_formatter(lambda v, _: pc(v)); b1.set_ylim(0, 0.47); b1.grid(axis="x", visible=False)
b1.set_title(f"{pc(sum(W_['nsta_share']['su'][:2]))} of surface events are seen by only 3–4 stations", loc="left", fontsize=14, color=INK)
b2.bar(x, W_["by_nsta"]["su"], 0.7, color=SU)
for i, v in enumerate(W_["by_nsta"]["su"]): b2.text(i, v + 0.012, pc(v), ha="center", fontsize=12.5, color=INK)
b2.set_xticks(x, labs); b2.set_xlabel("stations that detected the event"); b2.yaxis.set_major_formatter(lambda v, _: pc(v)); b2.set_ylim(0, 0.7); b2.grid(axis="x", visible=False)
b2.set_title("…and those almost never get a location", loc="left", fontsize=14, color=INK)
foot(fig, "v1 ENVELOC (src/locate_events.py): 200 s from the v1 event time, 1–8 Hz envelopes; signal test = 99th-percentile envelope / median ≥ 5.\n"
          "All 849,607 v1 su and px were tried. Explosions behave the same (12% located).")
fig.savefig(f"{OUT}/2_why_few.png"); plt.close(fig)

# ---------- L3: AmpLoc v1 ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
nsp = S["su_total"] + sum(S["det_year"]["px"]); has = int(B.has.sum()); n5 = int(((B.ans >= 5) & (B.has == 1)).sum()); good = int(B.good.sum()); edge = int((B.edge == 1).sum())
head(fig, "AmpLoc v1: run only on ENVELOC's events, mostly weak fits", "Events left at each step (su and px), and where AmpLoc put them")
a = fig.add_axes([0.25, 0.17, 0.27, 0.6])
rows = [("v1 su + px events", nsp, MUTED), ("located by ENVELOC\n(AmpLoc was run on these)", S["env_total"], ENV), ("AmpLoc gave a location", has, AMP),
        ("… with ≥ 5 stations", n5, AMP), ("… and azimuth gap ≤ 200°", good, AMP)]
for i, (t, v, col) in enumerate(rows):
    a.barh(i, v, 0.66, color=col, alpha=1 if i < 3 else [0.75, 0.55][i - 3])
    a.text(v + nsp * 0.02, i, f"{v:,}  ({pc(v / nsp)})", va="center", fontsize=12.5, color=INK)
a.set_yticks(range(len(rows)), [r[0] for r in rows], fontsize=12.5); a.invert_yaxis(); a.set_xlim(0, nsp * 1.55); a.set_xticks([]); a.grid(False)
for sp in ("bottom", "left"): a.spines[sp].set_visible(False)
b = fig.add_axes([0.62, 0.17, 0.35, 0.6])
e_ = np.arange(0, 31, 1); he = np.histogram(B.d_env.clip(upper=30), e_)[0]; ha = np.histogram(B.d_amp.dropna().clip(upper=30), e_)[0]
b.axvspan(15, 21.2, color="#fde7dd", lw=0)
b.step(e_[:-1], he, where="post", color=ENV, lw=2); b.step(e_[:-1], ha, where="post", color=AMP, lw=2)
b.text(18.1, he.max() * 0.62, "edge of AmpLoc's\n30 × 30 km grid", ha="center", fontsize=12, color="#c0471c")
b.text(6, he.max() * 0.9, "ENVELOC", color=ENV, fontsize=13.5, fontweight="bold"); b.text(9, ha.max() * 1.25, "AmpLoc", color=AMP, fontsize=13.5, fontweight="bold")
b.set_xlabel("distance from the summit (km)"); b.set_ylabel("events per km"); b.yaxis.set_major_formatter(lambda v, _: f"{v / 1000:.0f}k"); b.set_xlim(0, 30)
b.set_title(f"{pc(edge / len(B))} of AmpLoc locations sit on the grid edge", loc="left", fontsize=14, color=INK)
foot(fig, "AmpLoc v1 = first full sweep (amp_method_id 120): one 15 s window, no signal-to-noise gate, best of 3 and 6 Hz.\n"
          "Grid edge: 14.5 km or more east-west or north-south from the summit. Percentages are of all v1 su and px events.")
fig.savefig(f"{OUT}/3_amploc.png"); plt.close(fig)

# ---------- L4: they disagree (example + separation) ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
both = B[B.has == 1]; gd = B[B.good]
head(fig, "For the same event, ENVELOC and AmpLoc are often 10 km apart", "One reference event, and the distance between the two locations for every event both methods located")
ex = X[(X.has == 1)].assign(gap_=lambda d: (d.err_amp - d.err_env)).sort_values("gap_")
ex = ex.iloc[int(len(ex) * 0.6)]
ax = fig.add_axes([0.03, 0.1, 0.38, 0.72]); cx, cy = basemap(ax, 16); stations(ax); rings(ax, cx, cy, (5, 10))
pts = [(ex.lon, ex.lat, PNSN, "*", 420, "PNSN (analyst)"), (ex.elon, ex.elat, ENV, "o", 170, "ENVELOC"), (ex.alon, ex.alat, AMP, "o", 170, "AmpLoc")]
for lo, la, col, mk, sz, t in pts:
    ax.scatter(mx(lo), my(la), s=sz, c=col, marker=mk, edgecolors="#ffffff", linewidths=1.5, zorder=8, label=t)
ax.legend(loc="lower left", fontsize=12, framealpha=0.9)
ax.set_title(f"PNSN surface event {pd.Timestamp(ex.t_x).strftime('%Y-%m-%d')}: ENVELOC {ex.err_env:.1f} km off, AmpLoc {ex.err_amp:.1f} km off", fontsize=11.5, color=INK, loc="left")
b = fig.add_axes([0.5, 0.17, 0.46, 0.6])
e_ = np.arange(0, 31, 1)
for d_, col, t in ((both.sep, AMP, "all events with both"), (gd.sep, "#a8461e", "AmpLoc ≥ 5 stations, gap ≤ 200°")):
    h = np.histogram(d_.clip(upper=30), e_)[0] / len(d_)
    b.step(e_[:-1], h, where="post", color=col, lw=2.2)
b.text(16, 0.055, f"all: median {both.sep.median():.1f} km", color=AMP, fontsize=13.5, fontweight="bold")
b.text(16, 0.047, f"good AmpLoc fits: {gd.sep.median():.1f} km", color="#a8461e", fontsize=13.5, fontweight="bold")
b.set_xlabel("distance between the ENVELOC and AmpLoc locations (km)"); b.set_ylabel("share of events per km"); b.yaxis.set_major_formatter(lambda v, _: pc(v)); b.set_xlim(0, 30)
b.text(29.5, -0.0005, "30+", fontsize=10, color=INK2, ha="center", va="top")
foot(fig, f"{len(both):,} events located by both methods ({len(gd):,} with a good AmpLoc fit). Last step holds everything beyond 29 km.")
fig.savefig(f"{OUT}/4_disagree.png"); plt.close(fig)

# ---------- L5: against PNSN ----------
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
a = X[X.has == 1].copy()
head(fig, f"Against PNSN: ENVELOC misses by {a.err_env.median():.1f} km, AmpLoc by {a.err_amp.median():.1f} km",
     f"The same {len(a)} PNSN surface events with a real (not station-pinned) location, both methods' v1 location")
ax = fig.add_axes([0.08, 0.15, 0.5, 0.63])
o = a.sort_values("err_env").reset_index(drop=True)
for i, r in o.iterrows():
    ax.plot([0, 1], [r.err_env, r.err_amp], color="#d9d8d2", lw=1, zorder=1)
ax.scatter(np.zeros(len(o)), o.err_env, s=36, color=ENV, zorder=3, edgecolors="#ffffff", linewidths=0.6)
ax.scatter(np.ones(len(o)), o.err_amp, s=36, color=AMP, zorder=3, edgecolors="#ffffff", linewidths=0.6)
for xx, v, col in ((0, a.err_env.median(), ENV), (1, a.err_amp.median(), AMP)):
    ax.plot([xx - 0.18, xx + 0.18], [v, v], color=col, lw=4, solid_capstyle="round", zorder=4)
    ax.text(xx + (-0.22 if xx == 0 else 0.22), v + (1.4 if xx == 0 else 0), f"median\n{v:.1f} km", ha="right" if xx == 0 else "left", va="center", fontsize=13, color=col, fontweight="bold")
ax.axhline(a.d_ref.median(), color=INK, lw=1.2, ls=(0, (4, 3)), zorder=2)
ax.text(1.68, a.d_ref.median() + 0.5, f"always 'the summit': {a.d_ref.median():.1f} km", ha="right", fontsize=11.5, color=INK)
ax.set_xticks([0, 1], ["ENVELOC", "AmpLoc"]); ax.set_xlim(-0.7, 1.7); ax.set_ylabel("distance from the PNSN location (km)"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, min(35, max(a.err_amp.max(), a.err_env.max()) + 2))
t = fig.add_axes([0.64, 0.15, 0.33, 0.63]); t.axis("off")
t.text(0, 0.95, f"ENVELOC closer for {pc((a.err_env < a.err_amp).mean())} of events", fontsize=16, fontweight="bold", color=INK, va="top")
t.text(0, 0.84, "AmpLoc − ENVELOC median: 4.9 to 9.8 km\n(90% bootstrap range): a real gap", fontsize=13.5, color=INK2, va="top")
t.text(0, 0.62, "Why AmpLoc v1 is so far off", fontsize=15, fontweight="bold", color=INK, va="top")
t.text(0, 0.53, "• its one 15 s window ended before\n  the shaking, so it fitted noise\n• no signal-to-noise gate\n• 5 or fewer stations for most events", fontsize=13, color=INK2, va="top")
t.text(0, 0.18, "Caution: the references sit near the summit,\nso guessing 'the summit' already scores well.\nThey rank the methods coarsely.", fontsize=12, color=MUTED, va="top")
foot(fig, f"References: 188 PNSN surface events with a real location, matched to a v1 event starting 20–70 s before ({len(X)} with an ENVELOC location).\n"
          "A 40–60 s window gives the same answer (2.9 vs 10.3 km, 32 events). Grey lines join the two locations of one event.")
fig.savefig(f"{OUT}/5_vs_pnsn.png"); plt.close(fig)
print("ok", has, n5, good, edge, len(B), nsp)
