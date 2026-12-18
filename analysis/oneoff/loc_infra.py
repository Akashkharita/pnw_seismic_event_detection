"""Where must logR129 be for the infrasound arrivals to agree?
Design 1: envelope back-projection (stack noise-normalised envelopes at t0 + r/c over a lat/lon grid, origin time and c free).
Design 2: per-array picks (envelope peak, and 3x-noise onset) + L1 grid fit, jackknife over arrays.
Distances are 3-D (source on the DEM surface, arrays on the DEM)."""
import sys, numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, hilbert
from scipy.interpolate import RegularGridInterpolator

EID = sys.argv[1] if len(sys.argv) > 1 else "logR129"
import pandas as _pd; _E = _pd.read_csv("/data/wsd01/ak287/source/epoch/env_store/events.csv").set_index("id")
FLOW = (float(_E.loc[EID, "lat"]), float(_E.loc[EID, "lon"])); SUMMIT = (46.8529, -121.7604)
q = np.load(f"/data/wsd01/ak287/subtype/infra/{EID}.npz", allow_pickle=True)
S = pd.read_csv("/data/wsd01/ak287/subtype/infra/stations.csv"); S["id"] = S.net + "." + S.sta
S = S.drop_duplicates("id").set_index("id")
dem = np.load("/data/wsd01/ak287/locate/tune/dem.npz")
Z = RegularGridInterpolator((dem["lats"], dem["lons"]), dem["z"], bounds_error=False, fill_value=np.nan)
OFF = 120.0; DT = 0.5

def km(la1, lo1, la2, lo2):
    return np.hypot((la1 - la2) * 111.19, (lo1 - lo2) * 111.19 * np.cos(np.radians(46.85)))

env, sta, alat, alon, snr = [], [], [], [], []
for i, s in enumerate(q["stations"]):
    x = np.asarray(q["data"][i], float); fs = float(q["fs"][i])
    if np.allclose(x, 0): continue
    y = sosfiltfilt(butter(4, [1, 10], "bandpass", fs=fs, output="sos"), x - x.mean())
    e = np.abs(hilbert(y)); k = int(2 * fs); e = np.convolve(e, np.ones(k) / k, "same")
    t = np.arange(len(e)) / fs - OFF
    tg = np.arange(-110, 600, DT); eg = np.interp(tg, t, e)
    nz = np.median(eg[(tg >= -110) & (tg < -45)])
    eg = eg / nz
    env.append(eg); sta.append(s); alat.append(S.loc[s, "lat"]); alon.append(S.loc[s, "lon"])
    snr.append(eg[(tg > 0) & (tg < 150)].max())
env = np.array(env); alat = np.array(alat); alon = np.array(alon); snr = np.array(snr)
aelev = Z(np.c_[alat, alon]) / 1000.0
print("arrays:", len(sta)); print(pd.DataFrame(dict(sta=sta, d_flow=km(alat, alon, *FLOW).round(1), peak_snr=snr.round(1))).to_string(index=False))

# grid
gla = np.arange(SUMMIT[0] - 0.11, SUMMIT[0] + 0.11, 0.002); glo = np.arange(SUMMIT[1] - 0.15, SUMMIT[1] + 0.15, 0.0027)
LA, LO = np.meshgrid(gla, glo, indexing="ij"); ZS = Z(np.c_[LA.ravel(), LO.ravel()]).reshape(LA.shape) / 1000.0
R = np.sqrt(km(LA[..., None], LO[..., None], alat, alon) ** 2 + (ZS[..., None] - aelev) ** 2)  # (nla, nlo, na)

def r_at(la, lo):
    zs = Z([[la, lo]])[0] / 1000.0
    return np.sqrt(km(la, lo, alat, alon) ** 2 + (zs - aelev) ** 2)

# ---------- design 1: back-projection ----------
use = snr > 2.0
L = np.log(np.clip(env, 1, None))  # log-SNR envelope, noise -> 0
T0 = np.arange(-40, 40.1, 1.0); CS = np.arange(0.30, 0.361, 0.01)
best = (-1, None)
stack_map = None
for c in CS:
    lag = R[..., use] / c; Lu = L[use]
    M = np.full(LA.shape, -1.0); Tb = np.zeros(LA.shape)
    for t0 in T0:
        idx = np.clip(np.round((t0 + lag + 110) / DT).astype(int), 0, env.shape[1] - 1)
        v = Lu[np.arange(Lu.shape[0]), idx].mean(-1)
        b = v > M; M[b] = v[b]; Tb[b] = t0
    j = np.unravel_index(M.argmax(), M.shape)
    print(f"BP c={c:.2f}: max stack {M[j]:.3f} at {LA[j]:.4f},{LO[j]:.4f}  t0={Tb[j]:+.0f}s  "
          f"d_flow={km(LA[j], LO[j], *FLOW):.1f} km  d_summit={km(LA[j], LO[j], *SUMMIT):.1f} km  elev={ZS[j]*1000:.0f} m")
    if M[j] > best[0]: best = (M[j], (c, j, Tb[j])); stack_map = M.copy()
c, j, tb = best[1]
thr = 0.9 * stack_map.max(); inside = stack_map >= thr
print(f"BP best: c={c:.2f}, {LA[j]:.4f},{LO[j]:.4f}, t0={tb:+.0f}; 90%-of-max region: lat {LA[inside].min():.3f}-{LA[inside].max():.3f}, "
      f"lon {LO[inside].min():.3f}-{LO[inside].max():.3f}, area {inside.sum()*0.222*0.206:.1f} km2")
fl = (np.abs(gla - FLOW[0]).argmin(), np.abs(glo - FLOW[1]).argmin())
print(f"BP stack at flow-log location: {stack_map[fl]:.3f} ({stack_map[fl]/stack_map.max():.2f} of max)")
np.savez("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/bp_" + EID + ".npz",
         M=stack_map, LA=LA, LO=LO, alat=alat, alon=alon, sta=np.array(sta), best=np.array([LA[j], LO[j]]))

# ---------- design 2: picks + L1 fit ----------
tg = np.arange(-110, 600, DT)
def picks(kind):
    p = np.full(len(sta), np.nan)
    for i in range(len(sta)):
        w = (tg > 5) & (tg < 160); e = env[i]
        if snr[i] < 2.5: continue
        if kind == "peak":
            k = int(5 / DT); es = np.convolve(e, np.ones(k) / k, "same"); p[i] = tg[w][es[w].argmax()]
        else:
            ab = np.where(w & (e > 3.0))[0]
            if len(ab): p[i] = tg[ab[0]]
    return p

def fit(p, cfix=None, mask=None):
    m = np.isfinite(p) if mask is None else (np.isfinite(p) & mask)
    out = None
    for c in ([cfix] if cfix else CS):
        tt = R[..., m] / c; res = p[m] - tt; t0 = np.median(res, -1)
        mis = np.abs(res - t0[..., None]).mean(-1)
        j = np.unravel_index(mis.argmin(), mis.shape)
        if out is None or mis[j] < out[0]: out = (mis[j], LA[j], LO[j], t0[j], c)
    return out

for kind in ("peak", "onset"):
    p = picks(kind); m = np.isfinite(p)
    print(f"\npicks ({kind}):", ", ".join(f"{s.split('.')[1]} {v:.0f}" for s, v in zip(sta, p) if np.isfinite(v)))
    mis, la, lo, t0, c = fit(p)
    print(f"L1 fit ({kind}, {m.sum()} arrays): {la:.4f},{lo:.4f} c={c:.2f} t0={t0:+.1f} mean|res|={mis:.1f}s  "
          f"d_flow={km(la, lo, *FLOW):.1f} km  d_summit={km(la, lo, *SUMMIT):.1f} km")
    rf = p[m] - r_at(*FLOW)[m] / c; print(f"  at flow-log location (c={c:.2f}): residuals", np.round(rf - np.median(rf), 0).astype(int).tolist(),
          f"mean|res|={np.abs(rf - np.median(rf)).mean():.1f}s")
    jk = []
    for k in np.where(m)[0]:
        mk = m.copy(); mk[k] = False; o = fit(p, mask=mk); jk.append((o[1], o[2]))
    jk = np.array(jk); dd = km(jk[:, 0], jk[:, 1], la, lo)
    print(f"  jackknife: max shift {dd.max():.1f} km, median {np.median(dd):.1f} km; lat {jk[:,0].min():.3f}-{jk[:,0].max():.3f} lon {jk[:,1].min():.3f}-{jk[:,1].max():.3f}")
