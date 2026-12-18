# Slides for Wes Thelen: the 4_disagree reference event (PNSN uw62169196), v1 ENVELOC and AmpLoc step by step, the AmpLoc
# changes, the improved AmpLoc on this event, and every station correction. Inputs from fetch.py, ladder.py, ladder2.py,
# env_v1.py, corr_spread.py (all in this folder). Run in the surface env.
import os, sys, json, re, pickle, warnings
import numpy as np, pandas as pd, matplotlib, obspy
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from obspy import UTCDateTime as T
warnings.filterwarnings("ignore")
R0 = "/home/ak287/pnw_seismic_event_detection"
sys.path.insert(0, f"{R0}/src/locate")
import amploc_fast as A
HERE = os.path.dirname(os.path.abspath(__file__)); os.chdir(HERE)
OUT = f"{R0}/dashboard/book/figures/wes_amploc"; os.makedirs(OUT, exist_ok=True)
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
ENV, AMP, PNSN, OKC, BAD, AMB, NEW = "#2a78d6", "#eb6834", "#0b0b0b", "#1baf7a", "#d03b3b", "#eda100", "#8a3ffc"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="AMPLOC FOLLOW-UP"):
    fig.text(0.035, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.035, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.035, 0.862, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.035, 0.012, t, fontsize=10, color=MUTED, va="bottom", linespacing=1.35)
def ttl(ax, t): ax.set_title(t, loc="left", fontsize=12.5, fontweight="bold", color=INK)

# ---------------------------------------------------------------- common data
T0 = T("2025-08-11T09:03:45.49")                                      # PNSN origin
P = (46.860333, -121.743); SUM = (46.85194, -121.76009)
V1_CAT = T("2025-08-11T09:02:50")                                     # v1 catalog time (rounded_start)
V1_AMP = V1_CAT - 5; V2_AMP = T("2025-08-11T09:03:50")                # AmpLoc windows: v1, v2 first of 8
kmxy = lambda la, lo: ((np.asarray(lo, float) - SUM[1]) * 111.19 * np.cos(np.radians(46.85)), (np.asarray(la, float) - SUM[0]) * 111.19)
def err(la, lo):
    x, y = kmxy(la, lo); px, py = kmxy(*P); return float(np.hypot(x - px, y - py))
COORD = {}
for line in open(f"{R0}/src/amploc-1.0.0/data/rainier/staInfo_rainier.txt"):
    if line[0] != "#":
        n, la, lo, el = line.strip().split("\t"); COORD.setdefault(n.split(".")[1], (float(la), float(lo), float(el)))
from pick_summit import STATIONS  # noqa: E402  (src/retrain on path via amploc_fast? add explicitly)
for ns, v in STATIONS.items(): COORD.setdefault(ns.split(".")[1], v)
raw = obspy.read("raw.mseed").select(component="Z"); raw.merge(fill_value=0)
LAD = pd.read_csv("ladder.csv")
EV = pickle.load(open("enveloc.pkl", "rb"))
a1 = pd.read_csv("amps_v1.csv"); a2 = pd.read_csv("amps_v2.csv")
L = pd.read_csv("/data/wsd01/ak287/locate/days/2025-08-11/locations.csv").set_index("id").loc["v2_1492930"]
CAT = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet").set_index("id").loc["v2_1492930"]
V1AMP = LAD.iloc[0]; V2AMP = LAD.iloc[4]
LOCS = dict(v1_env=(EV["v1"]["lat"], EV["v1"]["lon"]), v2_env=(EV["v2"]["lat"], EV["v2"]["lon"]), v1_amp=(V1AMP.lat, V1AMP.lon), v2_amp=(V2AMP.lat, V2AMP.lon), cat=(CAT.lat, CAT.lon))
ERR = {k: err(*v) for k, v in LOCS.items()}
print({k: round(v, 2) for k, v in ERR.items()})

# basemap (same as the book's location slides)
s = open(f"{R0}/dashboard/rainier_atlas.html").read()
G = json.loads(re.search(r'id="d-json">(.*?)</script>', s, re.S).group(1))["geo"]
SL, SO = G["summit"]; WORLD = 256 * 2 ** G["z"]
mx = lambda lon: (np.asarray(lon, float) + 180) / 360 * WORLD - G["x0"] * 256
def my(lat):
    r = np.radians(np.asarray(lat, float)); return (1 - np.log(np.tan(r) + 1 / np.cos(r)) / np.pi) / 2 * WORLD - G["y0"] * 256
BASE = Image.open(f"{R0}/dashboard/web/basemap_light.jpg").convert("L")
KMPX = 156543.03 * np.cos(np.radians(SL)) / 2 ** G["z"] / 1000
def basemap(ax, half_km=16, center=None):
    la, lo = center or (SL, SO); cx, cy = float(mx(lo)), float(my(la)); r = half_km / KMPX
    ax.imshow(BASE, cmap="gray", vmin=-60, vmax=330, extent=(0, BASE.width, BASE.height, 0), interpolation="bilinear")
    ax.set_xlim(cx - r, cx + r); ax.set_ylim(cy + r, cy - r); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values(): sp.set_visible(True); sp.set_color(AX)
    sx, sy = float(mx(SO)), float(my(SL)); ax.plot(sx, sy, "+", ms=13, mew=2, color=INK, zorder=6)
    ax.plot([cx + r - 6.5 / KMPX, cx + r - 1.5 / KMPX], [cy + r - 1.2 / KMPX] * 2, color=INK, lw=2.5, zorder=7)
    ax.text(cx + r - 4 / KMPX, cy + r - 1.6 / KMPX, "5 km", ha="center", va="bottom", fontsize=10, zorder=7)
def sta_tri(ax, names, color=INK, face="white", size=60, label=True, fs=8.5, z=5):
    for n in names:
        la, lo, _ = COORD[n]; ax.scatter(mx(lo), my(la), marker="v", s=size, c=face, edgecolors=color, linewidths=1.1, zorder=z, clip_on=True)
        if label: ax.text(mx(lo) + 7, my(la) - 4, n, fontsize=fs, color=INK, zorder=z + 1, clip_on=True, bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.6))
def pt(ax, la, lo, col, mk, sz, lab=None, z=9, ec="white"):
    ax.scatter(mx(lo), my(la), s=sz, c=col, marker=mk, edgecolors=ec, linewidths=1.5, zorder=z, label=lab)
def bp(tr, f1, f2):
    t = tr.copy(); t.detrend("demean"); t.taper(0.02); t.filter("bandpass", freqmin=f1, freqmax=min(f2, 0.45 * t.stats.sampling_rate), corners=4, zerophase=True); return t

# ================================================================ 1. the event
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
have = sorted({tr.stats.station for tr in raw if tr.stats.starttime <= T0 - 200 and tr.stats.endtime >= T0 + 150})
head(fig, "The event: PNSN surface event uw62169196, 11 Aug 2025",
     f"PNSN location 1.6 km ENE of the summit · {len(have)} CC/UW stations with data · our catalog: v2_1492930, QuakeXNet su (p = 0.99)")
ax = fig.add_axes([0.02, 0.07, 0.4, 0.71]); basemap(ax, 17)
sta_tri(ax, [n for n in have if n in COORD], fs=8)
pt(ax, *P, PNSN, "*", 420, "PNSN location")
ax.legend(loc="lower left", fontsize=10.5, framealpha=0.9, edgecolor="none")
ttl(ax, "Stations with data (▼) and the PNSN location (★)")
d = sorted(((err(*COORD[n][:2]), n) for n in have if n in COORD))[:13]
b = fig.add_axes([0.49, 0.29, 0.48, 0.5])
for i, (dk, n) in enumerate(d):
    tr = bp(raw.select(station=n)[0], 1, 20); t = tr.times() + (tr.stats.starttime - T0); w = (t > -30) & (t < 150)
    y = tr.data[w] / np.abs(tr.data[w]).max()
    yy = len(d) - 1 - i; b.plot(t[w], yy + 0.45 * y, color=INK, lw=0.4)
    b.text(-32, yy, f"{n}  {dk:.1f} km", ha="right", va="center", fontsize=9.5, color=INK)
b.axvline(0, color=BAD, lw=1.2, ls=(0, (4, 3))); b.text(2, -0.7, "PNSN origin 09:03:45.49 UTC", color=BAD, fontsize=10, va="bottom")
b.set_xlim(-30, 150); b.set_ylim(-0.8, len(d) - 0.2); b.set_yticks([]); b.spines["left"].set_visible(False)
b.set_xlabel("seconds after the PNSN origin time"); b.tick_params(labelsize=10)
ttl(b, "Vertical, 1–20 Hz, each trace scaled to its own peak (13 nearest)")
facts = [("PNSN", f"su · 09:03:45.49 UTC · {P[0]:.4f} N, {-P[1]:.4f} W · no magnitude"),
         ("Our catalog", f"su (p 0.992) · {int(CAT.n_sta)} stations, {int(CAT.n_snr10)} with SNR ≥ 10 · ML {CAT.M:.2f} ± {CAT.M_unc:.2f}"),
         ("Location", f"onset median · {ERR['cat']:.1f} km from PNSN · 90% radius {CAT.u90_km:.1f} km"),
         ("v1 catalog", "MR1349399 · time 09:02:50 (~55 s early) · 18 stations")]
for i, (k, v) in enumerate(facts):
    fig.text(0.49, 0.195 - i * 0.042, k, fontsize=11, fontweight="bold", color=INK, va="top")
    fig.text(0.585, 0.195 - i * 0.042, v, fontsize=10.5, color=INK2, va="top")
foot(fig, "Waveforms: EarthScope FDSN (Z channel of each station). PNSN location from the PNSN su catalog (event has analyst picks).")
fig.savefig(f"{OUT}/1_event.png"); plt.close(fig)

# ================================================================ 2. v1 ENVELOC
v1 = EV["v1"]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, f"Old ENVELOC (v1): {ERR['v1_env']:.1f} km from PNSN",
     "Cross-correlate smoothed envelopes at every station pair, then grid-search for the source that best explains the delays")
a = fig.add_axes([0.12, 0.2, 0.24, 0.58])
order = sorted(v1["used"], key=lambda n: err(*COORD[n][:2]))
for i, n in enumerate(order):
    e, off = v1["env"][n]; t = off + np.arange(len(e)) / 5.0 + (V1_CAT - T0); y = e / e.max(); yy = len(order) - 1 - i
    a.fill_between(t, yy, yy + 0.85 * y, color=ENV, alpha=0.3, lw=0); a.plot(t, yy + 0.85 * y, color=ENV, lw=1)
    a.text(t[0] - 4, yy + 0.25, f"{n}  SNR {v1['snr'][n]:.0f}", fontsize=9, ha="right", va="center", color=INK)
a.axvline(0, color=BAD, lw=1, ls=(0, (4, 3)))
a.set_ylim(-0.2, len(order)); a.set_yticks([]); a.spines["left"].set_visible(False); a.set_xlabel("s after the PNSN origin", fontsize=10.5); a.tick_params(labelsize=9.5)
drop = sorted(k for k in v1["snr"] if k not in v1["used"])
ttl(a, f"1. Envelopes kept ({len(order)} of {len(v1['snr'])} stations)")
a.text(0, -0.13, "dropped, SNR < 5: " + ", ".join(f"{k} {v1['snr'][k]:.1f}" for k in drop), transform=a.transAxes, fontsize=9, color=MUTED, va="top", wrap=True)
st_txt = ["Window: v1 catalog time\n09:02:50 to +200 s", "Stations: the 18 that detected the event", "Drop traces with any gap",
          "Demean, 5 s taper, resample 50 Hz", "Bandpass 1–8 Hz (3 poles, zero phase)", "Keep if robust SNR ≥ 5\n(99th pct / median of |Hilbert|)",
          "Envelope |Hilbert| → 5 Hz", "Lowpass 0.2 Hz, trim 10 s each end", "XCOR (Wech & Creager 2008):\nS travel times, C ≥ 0.5, auto grid"]
fig.text(0.415, 0.79, "2. Steps (src/locate_events.py)", fontsize=12.5, fontweight="bold", color=INK, va="top")
for i, t_ in enumerate(st_txt):
    fig.text(0.415, 0.745 - i * 0.063, f"{i + 1}", fontsize=11, fontweight="bold", color=ENV, va="top")
    fig.text(0.435, 0.745 - i * 0.063, t_, fontsize=10.5, color=INK, va="top", linespacing=1.2)
m = fig.add_axes([0.685, 0.13, 0.3, 0.6]); basemap(m, 13, center=(46.87, -121.75))
LA, LO, MI = v1["LAT"], v1["LON"], v1["mis"]
mm = np.nanmin(MI, axis=2) if MI.ndim == 3 else MI
la2 = LA[:, :, 0] if LA.ndim == 3 else LA; lo2 = LO[:, :, 0] if LO.ndim == 3 else LO
pc = m.pcolormesh(mx(lo2), my(la2), mm, cmap="viridis_r", shading="nearest", alpha=0.55, zorder=2)
sta_tri(m, order, label=True, fs=8)
pt(m, *LOCS["v1_env"], ENV, "o", 170, f"v1 ENVELOC ({ERR['v1_env']:.1f} km off)"); pt(m, *P, PNSN, "*", 380, "PNSN")
m.legend(loc="lower left", fontsize=10, framealpha=0.9, edgecolor="none")
cb = fig.colorbar(pc, ax=m, orientation="horizontal", fraction=0.035, pad=0.02); cb.set_label("misfit, best depth (yellow = delays fit best)", fontsize=9.5); cb.ax.tick_params(labelsize=8.5); cb.outline.set_visible(False)
ttl(m, "3. Misfit over the grid")
foot(fig, f"Re-run of v1 here gives {v1['lat']:.5f} N, {-v1['lon']:.5f} W, identical to the v1 catalog (46.88676, −121.74224, 12 traces). "
          "v1 ENVELOC was the catalog's only location;\nAmpLoc v1 was run on ENVELOC-located events only.")
fig.savefig(f"{OUT}/2_enveloc_v1.png"); plt.close(fig)

# ================================================================ 3. v1 AmpLoc
v1s = V1AMP.stations.split()
g1 = a1[(a1.freq == 6) & a1.nslc.str.split(".").str[1].isin(v1s) & (a1.snr > 1)].copy(); g1["sta"] = g1.nslc.str.split(".").str[1]
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, f"Old AmpLoc (v1): {ERR['v1_amp']:.1f} km from PNSN, because it measured noise",
     "Its one 15 s window began 5 s before the v1 catalog time, ~55 s ahead of the event, so every amplitude was background noise")
a = fig.add_axes([0.1, 0.43, 0.42, 0.35])
show = sorted(v1s, key=lambda n: err(*COORD[n][:2]))
for i, n in enumerate(show):
    tr = bp(raw.select(station=n)[0], 5, 7); t = tr.times() + (tr.stats.starttime - T0)
    en = np.abs(__import__("scipy.signal", fromlist=["hilbert"]).hilbert(tr.data)); en = np.convolve(en, np.ones(int(tr.stats.sampling_rate)) / tr.stats.sampling_rate, "same")
    w = (t > -200) & (t < 120); yy = len(show) - 1 - i; y = en[w] / en[w].max()
    a.plot(t[w], yy + 0.85 * y, color=INK, lw=0.6); a.text(-203, yy + 0.3, n, ha="right", va="center", fontsize=9.5)
a.axvspan(V1_AMP - 120 - T0, V1_AMP - T0, color="#d8d6cf", alpha=0.6, lw=0); a.text(V1_AMP - 60 - T0, -0.75, "noise (120 s)", ha="center", fontsize=9.5, color=INK2)
a.axvspan(V1_AMP - T0, V1_AMP + 15 - T0, color=AMP, alpha=0.45, lw=0); a.text(V1_AMP + 17 - T0, -0.75, "signal 15 s", ha="left", fontsize=9.5, color=AMP, fontweight="bold")
a.axvline(0, color=BAD, lw=1.2, ls=(0, (4, 3))); a.text(3, len(show) + 0.05, "PNSN origin", color=BAD, fontsize=9.5)
a.set_xlim(-200, 120); a.set_ylim(-1.0, len(show) + 0.5); a.set_yticks([]); a.spines["left"].set_visible(False); a.tick_params(labelsize=9.5)
a.set_xlabel("s after the PNSN origin", fontsize=10.5)
ttl(a, "1. The v1 window vs the event (5–7 Hz envelope, its 8 stations)")
c = fig.add_axes([0.1, 0.12, 0.42, 0.18])
g1 = g1.set_index("sta").loc[show]
c.bar(range(len(g1)), g1.snr, color=AMP, width=0.6); c.axhline(1, color=INK, lw=1, ls=(0, (3, 2)))
c.axhline(2, color=OKC, lw=1, ls=(0, (3, 2))); c.text(len(g1) - 0.5, 2.03, "v2 gate: SNR ≥ 2", color=OKC, fontsize=9.5, ha="right", va="bottom")
c.text(-0.45, 1.5, "v1 admission: SNR > 1 (dashed black)", color=INK, fontsize=9.5, ha="left", va="center")
for i, (n, r) in enumerate(g1.iterrows()): c.text(i, r.snr + 0.04, f"{r.snr:.2f}", ha="center", fontsize=9)
c.set_xticks(range(len(g1)), g1.index, fontsize=9.5); c.set_ylim(0, 2.5); c.set_ylabel("SNR", fontsize=10.5); c.tick_params(labelsize=9.5)
ttl(c, "2. Station SNR in that window: all at the noise floor")
m = fig.add_axes([0.6, 0.15, 0.38, 0.62]); basemap(m, 17, center=(46.85, -121.75))
sta_tri(m, show, face=AMP, color=INK, fs=8)
pt(m, *LOCS["v1_amp"], AMP, "o", 170, f"v1 AmpLoc ({ERR['v1_amp']:.1f} km off)"); pt(m, *LOCS["v1_env"], ENV, "o", 110, "v1 ENVELOC"); pt(m, *P, PNSN, "*", 380, "PNSN")
m.legend(loc="lower left", fontsize=10, framealpha=0.9, edgecolor="none")
m.text(0.98, 0.98, f"6 Hz · {int(V1AMP.n_sta)} stations · R² {V1AMP.r2:.2f}\nazimuthal gap {V1AMP.gap:.0f}° · depth {V1AMP.dep:.1f} km below sea level\n3 Hz: no fit stored",
       transform=m.transAxes, ha="right", va="top", fontsize=10, color=INK, bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="none", alpha=0.9))
ttl(m, "3. Fit to noise: source put 12.5 km east")
foot(fig, "v1 AmpLoc (AmpLoc 1.0, amp_method_id 120): window = catalog time − 5 s, 15 s; noise = 120 s before; response removed to velocity; 5–7 Hz (6 Hz) and 2–4 Hz (3 Hz);\n"
          "50 Hz, |Hilbert|, 15 s median; ÷ station correction; detecting stations with SNR > 1 only; LS fit ln A = ln A₀ + n ln r − πf r/(Qβ), Q 200, β 3.5 km/s;\n"
          "30 × 30 km grid at 0.5 km, 4 depths, refined to 0.25 km; highest R² wins. Our re-run reproduces the stored v1 row exactly (46.89252 N, 121.58613 W, R² 0.642).")
fig.savefig(f"{OUT}/3_amploc_v1.png"); plt.close(fig)

# ================================================================ 4. what changed
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "What we changed in AmpLoc, one step at a time",
     "Each step re-locates this event with only that change added; error = distance from the PNSN location")
steps = [("v1 as run", "catalog time −5 s; detecting stations with SNR > 1", LAD.iloc[0]),
         ("1. Window on the event onset", "start at our onset − 5 s (09:03:50) instead of the\nminute-rounded catalog time (~55 s early here)", LAD.iloc[1]),
         ("2. Station gate", "fit only stations with SNR ≥ 2; no location\nunless ≥ 5 such stations", LAD.iloc[2]),
         ("3. All AmpLoc stations", "the full 38-station list (minus QC'd bad spans),\nnot only the stations that detected the event", LAD.iloc[3]),
         ("4. Eight windows, keep the strongest", "8 × 15 s windows from onset − 5 s to +115 s;\nkeep the one with the largest fitted A₀ (v2)", LAD.iloc[4])]
cols = [AMP, "#c99a2e", "#6aa84f", "#2f9e8f", NEW]
m = fig.add_axes([0.02, 0.1, 0.36, 0.66]); basemap(m, 14, center=(46.865, -121.73))
pt(m, *P, PNSN, "*", 420, "PNSN", z=10)
for k, (nm, _, r) in enumerate(steps):
    if k in (3, 4) and abs(r.lat - steps[2][2].lat) < 1e-3 and abs(r.lon - steps[2][2].lon) < 1e-3 and k == 3:
        continue
    pt(m, r.lat, r.lon, cols[k], "o", 150, None)
    m.text(mx(r.lon) + 9, my(r.lat) - 9, nm.split(".")[0] if k else "v1", fontsize=11, fontweight="bold", color=cols[k], zorder=11,
           bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.8))
x = LAD.iloc[5]
m.annotate("", xy=(mx(steps[1][2].lon), my(steps[1][2].lat)), xytext=(mx(steps[0][2].lon), my(steps[0][2].lat)), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.2), zorder=8)
m.legend(loc="lower left", fontsize=10, framealpha=0.9, edgecolor="none")
ttl(m, "AmpLoc location after each step (2, 3, 4 coincide)")
x0 = 0.42
hdr = ["change", "", "error", "stations", "R²"]
for j, (h, xx) in enumerate(zip(hdr, [x0, x0, 0.8, 0.865, 0.94])):
    fig.text(xx, 0.79, h, fontsize=10.5, color=MUTED, fontweight="bold", va="top", ha="left" if j < 2 else "center")
for k, (nm, desc, r) in enumerate(steps):
    y = 0.745 - k * 0.105
    fig.text(x0, y, nm, fontsize=12, fontweight="bold", color=cols[k], va="top")
    fig.text(x0, y - 0.03, desc, fontsize=10, color=INK2, va="top", linespacing=1.2)
    fig.text(0.8, y, f"{r.err_km:.1f} km", fontsize=12.5, fontweight="bold", color=INK, va="top", ha="center")
    fig.text(0.865, y, f"{int(r.n_sta)}", fontsize=12, color=INK, va="top", ha="center"); fig.text(0.94, y, f"{r.r2:.2f}", fontsize=12, color=INK, va="top", ha="center")
y = 0.745 - 5 * 0.105
fig.text(x0, y, "Why the gate matters (not on this event):", fontsize=11.5, fontweight="bold", color=BAD, va="top")
fig.text(x0, y - 0.03, f"without it, the strongest of the 8 windows here is a late, noisy one → {x.err_km:.1f} km off.\n"
         "On 119 PNSN events with a real location the gate cuts the 90th-percentile error from 12.3 to 6.4 km\n(median 2.6 → 2.4 km). Also: 6 Hz only (3 Hz decays too little over 10 km to locate).",
         fontsize=10, color=INK2, va="top", linespacing=1.3)
foot(fig, "All steps use the same amplitudes (src/locate/amploc_fast.py, an exact re-implementation of AmpLoc: amplitude ratio 1.00, locations 0.001 km apart), corrections,\n"
          "model and grid. The window fix is what moves this event; the gate swaps a 17-station fit with R² 0.50 for a 6–7-station fit with R² 0.87.")
fig.savefig(f"{OUT}/4_amploc_changes.png"); plt.close(fig)

# ================================================================ 5. improved AmpLoc on this event
S = A.AmpLocSetup(); F = 6; B = np.pi * F / (S.Q * S.beta)
g = a2[(a2.win == 0) & (a2.freq == F)].drop_duplicates("nslc"); g = g[g.nslc.isin(S.sta_index)].copy()
gg = g[g.snr >= 2]
fit = A.fit_window(gg.nslc.values, gg.amp.values, S, F)
idx = np.array([S.sta_index[n] for n in gg.nslc]); lnA = np.log(gg.amp.values)
res, _, _ = A._ls_surface(S.coarse_epi[..., idx], S.sta_el[idx], lnA, S.depvec, B, S.min_stas, S.restrict_slope); R2 = res.max(-1)
def line_fit(lat, lon, dep):
    epi = A.epi_km(np.array([lat]), np.array([lon]), S.sta_lat[idx], S.sta_lon[idx])[0, 0]
    rr = np.sqrt(epi ** 2 + (dep + S.sta_el[idx]) ** 2); xv, yv = np.log(rr), lnA + B * rr
    sl, ic = np.polyfit(xv, yv, 1); pred = ic + sl * xv
    return rr, sl, ic, 1 - np.sum((yv - pred) ** 2) / np.sum((yv - yv.mean()) ** 2)
rb, slb, icb, r2b = line_fit(fit["latitude"], fit["longitude"], fit["depth"])
LA_, LO_ = np.meshgrid(S.latvec, S.lonvec, indexing="ij")
rp, slp, icp, r2p = line_fit(*P, fit["depth"])
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, f"Improved AmpLoc on this event: {ERR['v2_amp']:.1f} km from PNSN",
     f"First window (09:03:50–09:04:05, 6 Hz): {len(gg)} of {len(g)} stations pass SNR ≥ 2; ENVELOC v2 is {ERR['v2_env']:.1f} km off, the catalog location {ERR['cat']:.1f} km")
a = fig.add_axes([0.02, 0.13, 0.31, 0.63]); basemap(a, 17)
g["sta"] = g.nslc.str.split(".").str[1]
for _, r in g.iterrows():
    ok = r.snr >= 2; la, lo, _ = COORD[r.sta]
    a.scatter(mx(lo), my(la), marker="v", s=90 if ok else 45, c=AMB if ok else "white", edgecolors=INK, linewidths=0.9, zorder=5)
    if ok: a.text(mx(lo) + 8, my(la) - 5, f"{r.sta} {r.snr:.1f}", fontsize=9, zorder=6, bbox=dict(boxstyle="round,pad=0.05", fc="white", ec="none", alpha=0.7))
pt(a, *P, PNSN, "*", 380)
a.legend(handles=[Line2D([], [], marker="v", ls="", color=AMB, mec=INK, ms=10, label="used (SNR ≥ 2, value shown)"),
                  Line2D([], [], marker="v", ls="", color="white", mec=INK, ms=7, label="dropped (SNR < 2)"),
                  Line2D([], [], marker="*", ls="", color=PNSN, mec="white", ms=14, label="PNSN")], loc="lower left", fontsize=9.5, framealpha=0.9, edgecolor="none")
ttl(a, "1. Corrected 6 Hz amplitude at each station")
for k, (rr, sl, ic, r2, t_, col) in enumerate(((rp, slp, icp, r2p, "Trial point: the PNSN location", INK2), (rb, slb, icb, r2b, "AmpLoc's best point", AMP))):
    b = fig.add_axes([0.4, 0.5 - k * 0.32, 0.25, 0.22])
    b.scatter(rr, lnA / np.log(10), s=32, color=AMB, edgecolor=INK, lw=0.5, zorder=3)
    for r_, v_, n_ in zip(rr, lnA / np.log(10), gg.nslc.str.split(".").str[1]): b.text(r_ * 1.03, v_, n_, fontsize=8, va="center", color=INK2)
    xs = np.linspace(rr.min() * 0.9, rr.max() * 1.05, 100); b.plot(xs, (ic + sl * np.log(xs) - B * xs) / np.log(10), color=col, lw=2)
    b.set_xscale("log"); b.set_xticks([2, 3, 5, 10, 20]); b.set_xticklabels(["2", "3", "5", "10", "20"]); b.minorticks_off()
    b.set_xlabel("distance from the trial point (km)", fontsize=10); b.set_ylabel("log₁₀ A (m/s)", fontsize=10); b.tick_params(labelsize=9.5); b.grid(color=GRID, lw=0.6)
    b.text(0.03, 0.05, f"R² = {r2:.2f}, n = {sl:.2f}", transform=b.transAxes, ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=col)
    b.set_title(t_, loc="left", fontsize=11, fontweight="bold", color=col)
fig.text(0.4, 0.785, "2. Amplitude vs distance", fontsize=12.5, fontweight="bold", color=INK)
m = fig.add_axes([0.69, 0.2, 0.3, 0.56]); basemap(m, 15)
pc = m.pcolormesh(mx(LO_), my(LA_), np.clip(R2, 0, 1), cmap="magma", shading="nearest", alpha=0.6, vmin=0, vmax=1, zorder=2)
pt(m, *LOCS["v2_amp"], AMP, "o", 160, f"AmpLoc v2 ({ERR['v2_amp']:.1f} km)"); pt(m, *LOCS["v2_env"], ENV, "s", 110, f"ENVELOC v2 ({ERR['v2_env']:.1f} km)")
pt(m, *LOCS["cat"], OKC, "D", 100, f"catalog location ({ERR['cat']:.1f} km)"); pt(m, *P, PNSN, "*", 380, "PNSN")
m.legend(loc="lower left", fontsize=9, framealpha=0.9, edgecolor="none")
cb = fig.colorbar(pc, ax=m, orientation="horizontal", fraction=0.04, pad=0.02); cb.set_label("fit R² at each grid point (best depth)", fontsize=9.5); cb.ax.tick_params(labelsize=8.5); cb.outline.set_visible(False)
ttl(m, "3. R² over the grid")
foot(fig, f"AmpLoc v2 = {fit['latitude']:.5f} N, {-fit['longitude']:.5f} W, {-fit['depth']:.1f} km above sea level, R² {fit['residual']:.2f}, {len(gg)} stations, gap {fit['gap']:.0f}° (same as the production catalog row).\n"
          "AmpLoc is not used for catalog locations (median error 2.6 km vs ENVELOC 1.8 km on 120 PNSN events with a real location; 90% within ~10 km);\n"
          "it is a timing-free cross-check. Fit at the PNSN location: R² 0.44, because FMW and OBSR are off the decay curve.")
fig.savefig(f"{OUT}/5_amploc_v2.png"); plt.close(fig)

# ================================================================ 6/7. station corrections
CDIR = f"{R0}/src/amploc-1.0.0/data/rainier/corrections"
FQ = [1.5, 3, 6, 9, 12, 15]
C = {}
for f in FQ:
    for line in open(f"{CDIR}/rainierCorrections_M3_{f}.txt"):
        k, c, _, n = line.strip().split("\t"); C.setdefault(k, {})[f] = (float(c), int(n))
SP = pd.DataFrame(json.load(open("corr_spread.json")))
cfg_nslc = list(S.nslc)
allsta = sorted(set(C) | set(cfg_nslc), key=lambda k: (k.split(".")[0], k.split(".")[1], k))
rows = []
for k in allsta:
    sta = k.split(".")[1]; la, lo, el = COORD.get(sta, (np.nan, np.nan, np.nan)); r = dict(nslc=k, lat=la, lon=lo, elev_m=el)
    for f in FQ:
        c, n = C.get(k, {}).get(f, (np.nan, 0)); r[f"corr_{f:g}Hz"] = c; r[f"n_{f:g}Hz"] = n
    for f in (3, 6):
        q = SP[(SP.scnl == k) & (SP.freq == f)]
        r[f"q25_{f}Hz"] = float(q.q25.iloc[0]) if len(q) else np.nan; r[f"q75_{f}Hz"] = float(q.q75.iloc[0]) if len(q) else np.nan
    r["in_amploc_list"] = k in cfg_nslc
    r["used_v1_event"] = sta in v1s and k in set(a1[(a1.freq == 6) & (a1.snr > 1)].nslc)
    r["used_v2_event"] = k in set(gg.nslc)
    rows.append(r)
CT = pd.DataFrame(rows); CT.to_csv(f"{OUT}/amploc_station_corrections.csv", index=False)
print(CT[["nslc", "corr_3Hz", "n_3Hz", "corr_6Hz", "n_6Hz", "used_v1_event", "used_v2_event"]].to_string())

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Station corrections: site amplification relative to CC.OBSR",
     "Coda of distant earthquakes is the same everywhere except for the site, so station coda ÷ OBSR coda = that station's site factor")
a = fig.add_axes([0.07, 0.26, 0.55, 0.5])
K = CT[CT[["corr_3Hz", "corr_6Hz"]].notna().any(axis=1)].copy()
K = K.sort_values("corr_6Hz", na_position="last").reset_index(drop=True)
for j, (f, col, dx) in enumerate(((3, ENV, -0.17), (6, AMP, 0.17))):
    v = K[f"corr_{f}Hz"]; ok = v.notna()
    a.vlines(K.index[ok] + dx, K[f"q25_{f}Hz"][ok], K[f"q75_{f}Hz"][ok], color=col, lw=2.2, alpha=0.45)
    a.scatter(K.index[ok] + dx, v[ok], s=26, color=col, edgecolor="white", lw=0.6, zorder=3, label=f"{f} Hz (dot = correction, bar = 25–75% of events)")
a.set_yscale("log"); a.set_ylim(0.04, 6); a.axhline(1, color=INK, lw=0.8, ls=(0, (3, 2)))
a.set_xticks(K.index, [n.replace("..", ".") for n in K.nslc], rotation=90, fontsize=8.5); a.set_xlim(-0.7, len(K) - 0.3)
a.set_ylabel("correction (station ÷ OBSR)"); a.grid(axis="y", color=GRID, lw=0.6); a.tick_params(axis="y", labelsize=10)
h_, l_ = a.get_legend_handles_labels()
a.legend(h_ + [Line2D([], [], marker="o", ls="", color=OKC, ms=6)], l_ + ["on the axis: station used for this event (v2)"], loc="upper left", fontsize=9.5, frameon=False)
for i, r in K.iterrows():
    if r.used_v2_event: a.text(i, 0.045, "●", color=OKC, ha="center", fontsize=8)
ttl(a, "Corrections at 3 and 6 Hz, sorted by the 6 Hz value")
steps = ["M ≥ 2 earthquakes 50–150 km from the\nsummit, 2010–2025 (905 events)",
         "Vertical channels; coda windows 5.12 s long at\n30, 35 … 60 s after 2 × the S travel time",
         "Bands 2–4 Hz (3 Hz) and 5–7 Hz (6 Hz),\nvelocity; keep windows with coda SNR ≥ 2",
         "Per event: station coda ÷ CC.OBSR coda\n(OBSR: long-lived reference, = 1 by definition)",
         "Correction = median over events;\nkept only if ≥ 20 events shared with OBSR",
         "At locate time: amplitude ÷ correction\n(0.2 → ×5); no correction → left as is"]
fig.text(0.665, 0.79, "How they are computed (method key 3)", fontsize=12.5, fontweight="bold", color=INK, va="top")
for i, t_ in enumerate(steps):
    fig.text(0.665, 0.74 - i * 0.085, f"{i + 1}", fontsize=11, fontweight="bold", color=AMB, va="top")
    fig.text(0.685, 0.74 - i * 0.085, t_, fontsize=10.5, color=INK, va="top", linespacing=1.25)
foot(fig, "Same corrections in v1 and v2 (rainierCorrections_M3_<f>.txt, built 6 Sep 2026; Mayeda et al. 1991, Koyanagi et al. 1992). All six bands: amploc_station_corrections.csv.\n"
          "Outliers: CC.SR41 at 6 Hz is 2.9 (25–75%: 2.0–3.8, 33 events, no 3 Hz value); UW.STAR, nearest the summit, is the quietest site (0.08 at 6 Hz).")
fig.savefig(f"{OUT}/6_corrections_method.png"); plt.close(fig)

# table slide
fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "Every station correction AmpLoc uses", "Factor each station's amplitude is divided by (number of events behind it); CC.OBSR..BHZ is the reference")
TT = CT[CT.in_amploc_list | CT[["corr_3Hz", "corr_6Hz"]].notna().any(axis=1)].copy()
cols3 = [0.035, 0.355, 0.675]; per = int(np.ceil(len(TT) / 3))
fmt = lambda c, n: "—" if not np.isfinite(c) else f"{c:.2f} ({n})"
for j in range(3):
    part = TT.iloc[j * per:(j + 1) * per]; x = cols3[j]
    for h, dx in (("station", 0), ("3 Hz", 0.125), ("6 Hz", 0.2)):
        fig.text(x + dx, 0.81, h, fontsize=10.5, fontweight="bold", color=MUTED, va="top")
    for i, (_, r) in enumerate(part.iterrows()):
        y = 0.775 - i * 0.0385; col = INK if r.in_amploc_list else MUTED
        mark = ("◆" if r.used_v2_event else "") + ("◇" if r.used_v1_event else "")
        fig.text(x, y, r.nslc, fontsize=10, color=col, va="top", family="DejaVu Sans Mono")
        fig.text(x + 0.125, y, fmt(r.corr_3Hz, r.n_3Hz), fontsize=10, color=col, va="top")
        fig.text(x + 0.2, y, fmt(r.corr_6Hz, r.n_6Hz), fontsize=10, color=col, va="top")
        if mark: fig.text(x + 0.27, y, mark, fontsize=10, color=OKC, va="top")
nocorr = [k for k in cfg_nslc if not np.isfinite(CT.set_index("nslc").loc[k, "corr_6Hz"])]
fig.text(0.035, 0.13, "— = no correction (fewer than 20 events shared with OBSR); these stations' amplitudes are used uncorrected:\n" + ", ".join(n.replace("..", ".") for n in nocorr),
         fontsize=10, color=INK2, va="top", linespacing=1.4)
fig.text(0.035, 0.065, "◆ used in the improved AmpLoc location of this event (6 Hz)    ◇ used by v1 AmpLoc (6 Hz)    grey = has a correction but not in AmpLoc's station list",
         fontsize=10, color=OKC, va="top")
foot(fig, "Source: src/amploc-1.0.0/data/rainier/corrections/rainierCorrections_M3_<f>.txt (station, correction, centre frequency, events). Locations now use 6 Hz only.")
fig.savefig(f"{OUT}/7_corrections_table.png"); plt.close(fig)
print("done", sorted(os.listdir(OUT)))
