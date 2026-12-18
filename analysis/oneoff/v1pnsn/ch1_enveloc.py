# ENVELOC how-it-works slide on one real reference event (run in the enveloc env). Same call as src/locate/xcor.py.
import os, sys, io, contextlib, json
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from obspy import Trace, Stream, UTCDateTime
from obspy.core.util import AttribDict
R0 = "/home/ak287/pnw_seismic_event_detection"; sys.path.insert(0, f"{R0}/src/locate"); sys.path.insert(0, f"{R0}/src/retrain")
from pick_summit import STATIONS
import envmethods as EM
from enveloc.core import XCOR
OUT = f"{R0}/dashboard/book/figures/ch1_intro"
INK, INK2, MUTED, GRID, AX, BG = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#ffffff"
SU, AMB, BAD, OKC = "#2a78d6", "#eda100", "#d03b3b", "#1baf7a"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": AX, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": BG, "axes.facecolor": BG, "savefig.facecolor": BG})
def head(fig, t, s, eb="LOCATION"):
    fig.text(0.04, 0.955, eb, fontsize=12, color=AMB, fontweight="bold", va="top")
    fig.text(0.04, 0.918, t, fontsize=22, fontweight="bold", color=INK, va="top"); fig.text(0.04, 0.858, s, fontsize=13.5, color=INK2, va="top")
def foot(fig, t): fig.text(0.04, 0.012, t, fontsize=10, color=MUTED, va="bottom")

DAY, EID = "2015-03-12", "v2_389813"
z = np.load(f"/data/wsd01/ak287/locate/days/{DAY}/env.npz")
st = Stream()
for k in sorted(f for f in z.files if f.startswith(EID + "|")):
    _, ns, off, snr = k.split("|"); net, sta = ns.split("."); la, lo, el = STATIONS[ns]
    tr = Trace(z[k].astype(np.float64), header=dict(network=net, station=sta, channel="EHZ", sampling_rate=EM.FS_ENV, starttime=UTCDateTime(2000, 1, 1) + float(off)))
    tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el); st += tr
XC = XCOR(st.copy(), plot=False, interact=False)
with contextlib.redirect_stdout(io.StringIO()):
    loc = XC.locate()
LA, LO = float(loc.latitude), float(loc.longitude)
G = XC._grid; mis = np.reshape(np.array(XC.misfit), np.shape(G["LON"]), order="F")
REF = pd.read_csv("/data/wsd01/ak287/locate/uncert/ref_pnsn.csv"); p = REF[REF.cat_id == EID].iloc[0]
SUM = (46.85194, -121.76009); cl = np.cos(np.radians(SUM[0]))
xy = lambda la, lo: ((np.asarray(lo) - SUM[1]) * 111.32 * cl, (np.asarray(la) - SUM[0]) * 110.57)
ex, ey = xy(LA, LO); px_, py_ = xy(p.lat, p.lon); err = float(np.hypot(ex - px_, ey - py_))
S = pd.DataFrame([dict(sta=tr.stats.station, ns=f"{tr.stats.network}.{tr.stats.station}", la=tr.stats.coordinates.latitude, lo=tr.stats.coordinates.longitude) for tr in st])
S["x"], S["y"] = xy(S.la, S.lo); S["d"] = np.hypot(S.x - px_, S.y - py_)
order = S.sort_values("d").sta.tolist()
print(dict(loc=(LA, LO), pnsn=(p.lat, p.lon), err=round(err, 2), mlag=XC._mlag, grid={k: np.shape(v) for k, v in G.items()}, misfit=mis.shape, stations=order))

fig = plt.figure(figsize=(12.8, 7.2), dpi=150)
head(fig, "How ENVELOC locates an event", f"A real surface event (PNSN {p.evid}, {DAY}): compare the shaking at every pair of stations, then find the best spot")
# 1: envelopes
a = fig.add_axes([0.11, 0.22, 0.23, 0.54])
for i, s_ in enumerate(order):
    tr = st.select(station=s_)[0]; t = tr.times() + (tr.stats.starttime - UTCDateTime(2000, 1, 1)); y = tr.data / tr.data.max()
    yy = len(order) - 1 - i; a.fill_between(t, yy, yy + 0.85 * y, color=SU, alpha=0.35, lw=0); a.plot(t, yy + 0.85 * y, color=SU, lw=1)
    a.plot(t[np.argmax(y)], yy + 0.85, "v", ms=5, color=INK)
    a.text(-11, yy + 0.2, f"{s_}  {S.set_index('sta').d[s_]:.0f} km", fontsize=9.5, ha="right", va="center", color=INK)
a.set_xlim(-10, 60); a.set_ylim(-0.2, len(order)); a.set_yticks([]); a.spines["left"].set_visible(False)
a.set_xlabel("s after onset (▼ peak; nearest on top)", fontsize=10.5); a.tick_params(labelsize=10)
a.set_title("1. Envelope at each station", loc="left", fontsize=12, fontweight="bold", color=INK)
# 2: one pair
i_, j_ = order[0], order[-3]
A_ = st.select(station=i_)[0].data; B_ = st.select(station=j_)[0].data
A0, B0 = (A_ - A_.mean()) / (A_.std() * len(A_)), (B_ - B_.mean()) / B_.std()
lags = np.arange(-XC._mlag, XC._mlag + 1); cc = np.array([np.sum(A0[max(0, -l):len(A0) - max(0, l)] * B0[max(0, l):len(B0) - max(0, -l)]) for l in lags])
kbest = int(np.argmax(cc)); lag_s = lags[kbest] / EM.FS_ENV
b = fig.add_axes([0.4, 0.52, 0.25, 0.24]); t = np.arange(len(A_)) / EM.FS_ENV - 10
b.plot(t, A_ / A_.max(), color=SU, lw=1.6, label=i_); b.plot(t, B_ / B_.max(), color=BAD, lw=1.6, label=j_)
b.plot(t - lag_s, B_ / B_.max(), color=BAD, lw=1.0, ls=(0, (3, 2)), alpha=0.8, label=f"{j_} moved {-lag_s:+.1f} s")
b.set_xlim(-10, 60); b.set_yticks([]); b.spines["left"].set_visible(False); b.tick_params(labelsize=9.5); b.set_xlabel("s", fontsize=10)
b.legend(fontsize=9, frameon=False, loc="upper right"); b.set_title("2. Compare two stations", loc="left", fontsize=12, fontweight="bold", color=INK)
c = fig.add_axes([0.4, 0.22, 0.25, 0.2])
c.plot(lags / EM.FS_ENV, cc, color=INK, lw=1.6); c.axvline(lag_s, color=BAD, lw=1.4, ls=(0, (3, 2)))
c.axhline(XC.Cmin, color=MUTED, lw=1, ls=(0, (2, 2))); c.text(lags[0] / EM.FS_ENV, XC.Cmin + 0.02, f"pairs below {XC.Cmin} are dropped", fontsize=8.5, color=MUTED, va="bottom")
c.text(lag_s, cc[kbest] + 0.03, f"best delay {lag_s:+.1f} s, C = {cc[kbest]:.2f}", fontsize=9.5, ha="center", va="bottom", color=BAD)
c.set_xlabel("delay tried (s)", fontsize=10); c.set_ylabel("correlation", fontsize=10); c.tick_params(labelsize=9.5); c.set_ylim(min(cc.min(), 0) - 0.05, 1.12)
c.set_title("Slide one past the other: best delay and match C", loc="left", fontsize=11, fontweight="bold", color=INK)
# 3: grid misfit
m_ = fig.add_axes([0.69, 0.25, 0.29, 0.51])
LAT, LON = G["LAT"], G["LON"]
mm = np.nanmin(mis, axis=2) if mis.ndim == 3 else mis
gx, gy = xy(LAT[:, :, 0] if LAT.ndim == 3 else LAT, LON[:, :, 0] if LON.ndim == 3 else LON)
pc = m_.pcolormesh(gx, gy, mm, cmap="viridis_r", shading="nearest", alpha=0.9)
m_.plot(gx.ravel(), gy.ravel(), ".", ms=1.5, color="white", alpha=0.5)
m_.plot(S.x, S.y, "^", ms=9, color="white", mec=INK, mew=1, ls="")
for _, r in S.iterrows(): m_.text(r.x + 0.6, r.y + 0.6, r.sta, fontsize=8.5, color=INK, bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.7))
m_.plot(ex, ey, "o", ms=11, color=AMB, mec=INK, mew=1.2, label="ENVELOC location")
m_.plot(px_, py_, "*", ms=15, color=OKC, mec=INK, mew=1, label=f"PNSN analyst location ({err:.1f} km away)")
m_.plot(0, 0, "+", ms=10, color="white", mew=2)
m_.set_aspect("equal"); m_.set_xticks([]); m_.set_yticks([])
m_.legend(fontsize=9, loc="lower left", framealpha=0.9, edgecolor="none")
cb = fig.colorbar(pc, ax=m_, orientation="horizontal", fraction=0.04, pad=0.03); cb.set_label("misfit (yellow = delays fit best)", fontsize=9.5); cb.ax.tick_params(labelsize=8.5); cb.outline.set_visible(False)
m_.set_title("3. Score every grid point", loc="left", fontsize=12, fontweight="bold", color=INK)
fig.text(0.04, 0.125, f"All {len(st) * (len(st) - 1) // 2} pairs give a delay; at each grid point ENVELOC predicts the delays from S-wave travel times\n"
         "and checks how well the envelopes correlate at those delays (a 3D search, shown here as the best depth at each point). The best point is the location.", fontsize=10.5, color=INK, va="top", linespacing=1.4)
foot(fig, "enveloc XCOR (Wech & Creager 2008) with package defaults: S travel times, correlation misfit, L1 norm, C ≥ 0.5, 20 × 25 × 10 grid over the stations used.\n"
          "Envelopes (src/locate/envmethods.py): vertical, 1–8 Hz, SNR ≥ 5, 0.2 Hz smoothing. Median error on 180 PNSN events with a real location: 1.9 km.")
fig.savefig(f"{OUT}/6_enveloc.png"); plt.close(fig)
