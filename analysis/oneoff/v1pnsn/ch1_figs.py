# Intro slides before the v1-vs-PNSN matching: how QuakeXNet detects, where it ran, what came out, when events happen.
import json, os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.colors import LightSource
R0 = "/home/ak287/pnw_seismic_event_detection"; OUT = f"{R0}/dashboard/book/figures/ch1_intro"; os.makedirs(OUT, exist_ok=True)
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
COL = {"su": "#2a78d6", "px": "#1baf7a", "eq": "#eb6834", "no": "#9a9993"}; AMB, BAD, TINT = "#eda100", "#d03b3b", "#f4f3ee"
NAME = {"su": "surface event", "eq": "earthquake", "px": "explosion", "no": "noise"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="QUAKEXNET ON RAINIER"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")

# ---------- 1: detection at one station ----------
EX = json.load(open(f"{R0}/data/label_rules/example_traces.json"))[0]
TR = {t["sta"]: t for t in EX["traces"]}
ST = "STAR"; tr = TR[ST]; P = tr["probs"]; env = tr["env"]
te = env["t0"] + np.arange(len(env["mx"])) * env["dt"]; mx, mn = np.array(env["mx"]), np.array(env["mn"])
T0, T1 = -60, 200
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "From continuous data to a detection", f"A real surface event, {EX['local_time'][:10]} (PNSN su, {EX['dist']:.0f} km from the summit), at station {ST}")
a = fig.add_axes([0.07, 0.58, 0.53, 0.19])
k = (te >= T0) & (te <= T1); sc = max(np.abs(mx[k]).max(), np.abs(mn[k]).max())
a.fill_between(te[k], mn[k] / sc, mx[k] / sc, color=INK2, lw=0)
pk = int(np.argmax(P["su_s"])); tc = P["t"][pk]
for j, (c_, al) in enumerate(((tc - 20, 0.10), (tc - 10, 0.16), (tc, 0.32))):
    a.add_patch(Rectangle((c_ - 50, -1.15 + 0.08 * j), 100, 2.3 - 0.16 * j, fc=COL["su"], alpha=al, ec=COL["su"] if j == 2 else "none", lw=1.5, zorder=0))
a.annotate("", (tc + 75, 1.3), (tc + 52, 1.3), arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.3))
a.text(tc - 50, 1.25, "100 s window, moves 10 s at a time", fontsize=10.5, color=INK, va="bottom")
a.set_xlim(T0, T1); a.set_ylim(-1.2, 1.45); a.set_yticks([]); a.spines["left"].set_visible(False); a.tick_params(axis="x", labelsize=10)
a.set_title("1. Continuous ground motion (envelope)", loc="left", fontsize=12, fontweight="bold", color=INK, pad=16)
b = fig.add_axes([0.07, 0.16, 0.53, 0.32])
t = np.array(P["t"])
for c in ["eq", "px", "su", "no"]:
    b.plot(t, P[c], "o", ms=3.5, color=COL[c], alpha=0.45)
    sm_ = P.get(c + "_s") or np.convolve(np.pad(P[c], 2, mode="edge"), np.ones(5) / 5, "valid")   # noise is not stored smoothed: same 5-window mean
    b.plot(t, sm_, color=COL[c], lw=2.4 if c == "su" else 1.6, label=NAME[c])
for d in tr["dets"]:
    if d["cls"] == "su": b.axvspan(max(d["start"], T0), min(d["end"], T1), color=COL["su"], alpha=0.1, zorder=0)
b.axhline(0.5, color=INK, lw=1, ls=(0, (4, 3))); b.axhline(0.15, color=MUTED, lw=1, ls=(0, (2, 3)))
b.text(T1 - 5, 0.52, "peak must reach 0.5", fontsize=9.5, ha="right", va="bottom", color=INK); b.text(T1 - 52, 0.17, "start / end at 0.15", fontsize=9.5, ha="right", va="bottom", color=MUTED)
b.set_xlim(T0, T1); b.set_ylim(0, 1.02); b.set_xlabel("s after the PNSN origin (probability plotted at each window's centre)", fontsize=10.5)
b.set_ylabel("probability", fontsize=11); b.tick_params(labelsize=10); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.legend(loc="upper right", fontsize=9.5, ncol=1, frameon=True, framealpha=0.9, edgecolor="none", handlelength=1.4, bbox_to_anchor=(1.0, 0.98))
b.set_title("2. One probability per class per window; dots raw, line smoothed (5 windows)", loc="left", fontsize=12, fontweight="bold", color=INK)
b.text(-45, 0.04, "su detection", fontsize=10, color=COL["su"], ha="left", va="bottom", fontweight="bold")
# 3: every station
c3 = fig.add_axes([0.69, 0.2, 0.26, 0.57])
order = sorted([s for s in TR if TR[s]["env"]], key=lambda s: -TR[s]["lat"])
for i, s in enumerate(order):
    e_ = TR[s]["env"]; tt = e_["t0"] + np.arange(len(e_["mx"])) * e_["dt"]; kk = (tt >= T0) & (tt <= T1)
    M_, m_ = np.array(e_["mx"])[kk], np.array(e_["mn"])[kk]; s_ = max(np.abs(M_).max(), np.abs(m_).max())
    y = len(order) - 1 - i
    c3.fill_between(tt[kk], y + 0.38 * m_ / s_, y + 0.38 * M_ / s_, color=INK2, lw=0)
    best = max(TR[s]["dets"], key=lambda d: d["max_prob"]) if TR[s]["dets"] else None
    if best:
        c3.add_patch(Rectangle((max(best["start"], T0), y - 0.45), min(best["end"], T1) - max(best["start"], T0), 0.9, fc=COL[best["cls"]], alpha=0.22, ec="none", zorder=0))
        c3.text(T1 + 5, y, best["cls"], fontsize=10, color=COL[best["cls"]], va="center", fontweight="bold")
    c3.text(T0 - 5, y, s, fontsize=9.5, ha="right", va="center", color=INK)
c3.set_xlim(T0, T1); c3.set_ylim(-0.7, len(order) - 0.3); c3.set_yticks([]); c3.spines["left"].set_visible(False); c3.tick_params(labelsize=10)
c3.set_xlabel("s", fontsize=10.5)
c3.set_title("3. Every station does the same", loc="left", fontsize=12, fontweight="bold", color=INK)
votes = pd.Series([max(TR[s]["dets"], key=lambda d: d["max_prob"])["cls"] for s in order if TR[s]["dets"]]).value_counts()
fig.text(0.65, 0.12, f"Detections close in time are grouped into one event;\nits label is the most common class: here {votes.get('su', 0)} of {votes.sum()} → su.",
         fontsize=11, color=INK, va="top", linespacing=1.4)
foot(fig, "QuakeXNet: 100 s windows of 3-component data at 100 Hz, step 10 s. Detection: smoothed probability above 0.15 with a peak ≥ 0.5 (src/detect.py).\n"
          "Right: each station's strongest detection, shaded in its class colour. Data: data/label_rules/example_traces.json.")
fig.savefig(f"{OUT}/1_detect.png"); plt.close(fig)

# ---------- 2: where it ran ----------
L = pd.read_csv(f"{R0}/data/detection_gpu/run_log.csv", dtype=str); L = L[L.status == "ok"].copy()
L["day"] = pd.to_datetime(L.tag.str[:8]); L["id"] = L.net + "." + L.sta; L = L[L.day.dt.year <= 2025]
first = L.groupby("id").day.min()
D = json.load(open(f"{R0}/dashboard/web/data.json"))["S"]; SL = pd.DataFrame(D); SL["id"] = SL.net + "." + SL.sta
SL = SL[SL.id.isin(first.index)].copy(); SL["first"] = SL.id.map(first).dt.year
SUM = (46.85194, -121.76009); cl = np.cos(np.radians(SUM[0]))
SL["x"] = (SL.lon - SUM[1]) * 111.32 * cl; SL["y"] = (SL.lat - SUM[0]) * 110.57
per_day = L.groupby("day").size().asfreq("D", fill_value=0)
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "A network that grew from 8 to 30 stations", f"{len(SL)} stations, {len(L):,} station-days of continuous data, each run through QuakeXNet")
sys.path.insert(0, "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/dem"); import dem
R = float(np.ceil(np.hypot(SL.x, SL.y).max() + 3))
m = fig.add_axes([0.05, 0.13, 0.4, 0.69])
g = dem.grid(SUM[0] - R / 110.57, SUM[0] + R / 110.57, SUM[1] - R / (111.32 * cl), SUM[1] + R / (111.32 * cl), 10); g = np.where(g < 0, 0, g)
m.imshow(LightSource(azdeg=315, altdeg=40).hillshade(g, vert_exag=1), cmap="Greys_r", extent=(-R, R, -R, R), vmin=-1.4, vmax=1.4, origin="upper", zorder=0)
for rr in (10, 20, 40):
    if rr < R:
        tt = np.linspace(0, 2 * np.pi, 200); m.plot(rr * np.sin(tt), rr * np.cos(tt), color=INK2, lw=0.8, ls=(0, (3, 2))); m.text(rr * 0.71, rr * 0.71, f"{rr} km", fontsize=9, color=INK2)
cm = plt.get_cmap("viridis"); nrm = matplotlib.colors.Normalize(2010, 2025)
for _, r in SL.sort_values("first", ascending=False).iterrows():
    m.plot(r.x, r.y, "^", ms=10, color=cm(nrm(r["first"])), mec=INK, mew=0.6, zorder=4)
m.plot(0, 0, "*", ms=15, color=AMB, mec=INK, mew=0.8, zorder=5); m.text(0.8, -1.5, "summit", fontsize=9.5, fontweight="bold", color=INK, zorder=5)
m.set_xlim(-R, R); m.set_ylim(-R, R); m.set_aspect("equal"); m.set_xticks([]); m.set_yticks([])
sm = matplotlib.cm.ScalarMappable(nrm, cm); cb = fig.colorbar(sm, ax=m, orientation="horizontal", fraction=0.04, pad=0.02, aspect=35)
cb.set_label("first year with data", fontsize=10.5); cb.ax.tick_params(labelsize=9); cb.outline.set_visible(False)
b = fig.add_axes([0.55, 0.47, 0.42, 0.33])
b.fill_between(per_day.index, per_day.rolling(30, min_periods=1).mean(), color=COL["su"], alpha=0.25, lw=0)
b.plot(per_day.index, per_day.rolling(30, min_periods=1).mean(), color=COL["su"], lw=1.8)
b.set_ylabel("stations running\n(30-day mean)", fontsize=11); b.tick_params(labelsize=10); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.set_title("Stations running per day", loc="left", fontsize=12.5, fontweight="bold", color=INK)
b.annotate("Sep–Oct 2022: 8 new\nstations 5–13 km out", (pd.Timestamp("2022-10-01"), per_day["2022-10"].mean()), (pd.Timestamp("2016-01-01"), 28),
           fontsize=10, color=INK, arrowprops=dict(arrowstyle="->", color=INK, lw=0.9))
yr = per_day.groupby(per_day.index.year).mean()
c_ = fig.add_axes([0.55, 0.13, 0.42, 0.22]); c_.bar(yr.index, yr.values, color=COL["su"], width=0.75)
for x_, v in yr.items(): c_.text(x_, v + 0.5, f"{v:.0f}", ha="center", va="bottom", fontsize=8.5, color=INK)
c_.set_title("Mean stations per day, by year", loc="left", fontsize=12.5, fontweight="bold", color=INK); c_.tick_params(labelsize=9.5)
c_.set_xticks(range(2010, 2026, 3)); c_.set_ylim(0, yr.max() * 1.25); c_.set_yticks([])
foot(fig, "Station-days where the model ran (data/detection_gpu/run_log.csv, status ok). Stations: UW and CC networks within the map; star = summit.")
fig.savefig(f"{OUT}/2_stations.png"); plt.close(fig)

# ---------- 3 + 4: the v1 catalog ----------
V = pd.read_parquet(f"{R0}/data/master_catalog.parquet", columns=["rounded_start", "most_common_class", "num_stations"])
V["t"] = pd.to_datetime(V.rounded_start, utc=True); V["loc"] = V.t.dt.tz_convert("America/Los_Angeles")
V["year"] = V.t.dt.year; V["cls"] = V.most_common_class; CL3 = ["su", "eq", "px"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "The first catalog (v1): 1.4 million events", f"{len(V):,} events, 2010–2025: station detections grouped into events, labelled by the most common class")
a = fig.add_axes([0.06, 0.2, 0.2, 0.58]); cnt = V.cls.value_counts().reindex(CL3)
a.bar(range(3), cnt.values, color=[COL[c] for c in CL3], width=0.65)
for i, v in enumerate(cnt.values): a.text(i, v * 1.02, f"{v / 1e3:,.0f}k\n{v / len(V):.0%}", ha="center", va="bottom", fontsize=10.5, color=INK)
a.set_xticks(range(3), [NAME[c] for c in CL3], fontsize=10.5, rotation=20); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_ylim(0, cnt.max() * 1.25)
a.set_title("Events by label", loc="left", fontsize=12.5, fontweight="bold", color=INK)
b = fig.add_axes([0.33, 0.2, 0.36, 0.58]); py = V.groupby(["year", "cls"]).size().unstack().reindex(columns=CL3)
for c in CL3: b.plot(py.index, py[c] / 1e3, "o-", color=COL[c], lw=2, ms=4.5, label=NAME[c])
b.set_ylabel("events per year (thousands)", fontsize=11); b.tick_params(labelsize=10); b.grid(axis="y", color=GRID); b.set_axisbelow(True)
b.legend(fontsize=10, frameon=False, loc="upper left"); b.set_xticks(range(2010, 2026, 3))
b.set_title("Events per year", loc="left", fontsize=12.5, fontweight="bold", color=INK)
ax2 = b.twinx(); ax2.plot(yr.index, yr.values, color=MUTED, lw=1.4, ls=(0, (3, 2))); ax2.set_ylabel("stations per day (dashed)", fontsize=10, color=MUTED)
ax2.tick_params(labelsize=9, colors=MUTED); ax2.spines["right"].set_visible(True); ax2.spines["right"].set_color(MUTED); ax2.set_ylim(0, yr.max() * 1.15)
c_ = fig.add_axes([0.78, 0.2, 0.19, 0.58]); ns = V.num_stations.clip(upper=15)
for c in CL3:
    h = ns[V.cls == c].value_counts(normalize=True).sort_index(); c_.plot(h.index, h.values, "o-", color=COL[c], lw=1.6, ms=3.5)
c_.set_xlabel("stations per event (15 = 15+)", fontsize=10.5); c_.yaxis.set_major_formatter(lambda q, _: f"{100 * q:.0f}%"); c_.tick_params(labelsize=10)
c_.grid(axis="y", color=GRID); c_.set_axisbelow(True); c_.set_title("Stations per event", loc="left", fontsize=12.5, fontweight="bold", color=INK)
fig.text(0.06, 0.1, f"Counts grow with the network (more stations, more small events seen). Median {V.num_stations.median():.0f} stations per event; "
         f"{(V.num_stations <= 3).mean():.0%} have the minimum of 3.\n'Earthquake' includes distant regional quakes; 'explosion' is checked against PNSN blasts in the next chapter.",
         fontsize=11, color=INK, va="top", linespacing=1.45)
foot(fig, "data/master_catalog.parquet (v1: QuakeXNet station detections grouped by start time, most_common_class). Stations per day: previous slide.")
fig.savefig(f"{OUT}/3_catalog.png"); plt.close(fig)

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Seasonal patterns in the v1 catalog", "v1 catalog; to remove network growth each month is compared with its own year")
V["month"] = V["loc"].dt.month; V["hour"] = V["loc"].dt.hour
a = fig.add_axes([0.07, 0.22, 0.4, 0.55])
for c in CL3:
    x = V[V.cls == c]; mm = x.groupby(["year", "month"]).size().unstack(fill_value=0)
    dim = np.array([pd.Period(f"2021-{k:02d}").days_in_month for k in range(1, 13)])
    rate = mm / dim; rel = rate.div(rate.mean(1), axis=0)                    # each year's monthly rate ÷ that year's mean
    med = rel.median(); q1, q3 = rel.quantile(0.25), rel.quantile(0.75)
    if c == "su": rel_su = med
    a.fill_between(range(1, 13), q1, q3, color=COL[c], alpha=0.15, lw=0); a.plot(range(1, 13), med, "o-", color=COL[c], lw=2.2, ms=5, label=NAME[c])
a.axhline(1, color=INK2, lw=1); a.set_xticks(range(1, 13), list("JFMAMJJASOND"), fontsize=10.5); a.tick_params(axis="y", labelsize=10)
a.set_ylabel("rate ÷ that year's mean", fontsize=11); a.grid(axis="y", color=GRID); a.set_axisbelow(True); a.legend(fontsize=10.5, frameon=False, loc="upper center", ncol=3)
a.set_title("Seasonal cycle by label (line: median year; band: middle half)", loc="left", fontsize=12.5, fontweight="bold", color=INK)
b = fig.add_axes([0.56, 0.22, 0.36, 0.55])
x = V[V.cls == "su"]; hm = x.groupby(["year", "month"]).size().unstack(fill_value=0).reindex(columns=range(1, 13), fill_value=0)
dpm = np.array([[pd.Period(f"{y}-{k:02d}").days_in_month for k in range(1, 13)] for y in hm.index]); hm = hm / dpm
im = b.imshow(hm.values, aspect="auto", cmap="Blues", origin="upper", extent=(0.5, 12.5, hm.index.max() + 0.5, hm.index.min() - 0.5))
b.set_xticks(range(1, 13), list("JFMAMJJASOND"), fontsize=10.5); b.set_yticks(range(2010, 2026, 3)); b.tick_params(axis="y", labelsize=10)
for s_ in b.spines.values(): s_.set_visible(False)
cax = fig.add_axes([0.93, 0.22, 0.012, 0.55]); cb = fig.colorbar(im, cax=cax); cb.set_label("surface events per day", fontsize=10.5); cb.ax.tick_params(labelsize=9); cb.outline.set_visible(False)
b.set_title("Surface events per day, every month 2010–2025", loc="left", fontsize=12.5, fontweight="bold", color=INK)
lo_m = int(np.argmin(rel_su.values)) + 1; hi_m = int(np.argmax(rel_su.values)) + 1
fig.text(0.07, 0.125, f"Surface events dip in mid-summer and peak in autumn ({pd.Timestamp(2021, hi_m, 1):%B} ×{rel_su.max():.2f}, {pd.Timestamp(2021, lo_m, 1):%B} ×{rel_su.min():.2f}); the colours also show the "
         "network growth\n(darker after 2018 and 2022). v1 'explosions' peak in Oct–Dec, which blasts would not; the next chapter checks them.",
         fontsize=11, color=INK, va="top", linespacing=1.45)
foot(fig, "data/master_catalog.parquet; local time. Left: each year's monthly rate ÷ that year's mean, median over 2010–2025.\n"
          "Time of day not shown: the v1 run has an excess of events after UTC midnight (all classes), not yet explained.")
fig.savefig(f"{OUT}/4_when.png"); plt.close(fig)
print(cnt.to_dict(), yr.round(1).to_dict(), rel_su.round(2).to_dict())
