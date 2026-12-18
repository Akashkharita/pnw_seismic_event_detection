"""Back azimuths of the logR129 sound at each CC array (3 sensors, 14-58 m aperture) by frequency-domain
Bartlett beamforming (semblance), then triangulation: grid search for the point whose site-to-source
azimuths best match, alone and combined with the travel-time back-projection. Synthetic check first."""
import sys, numpy as np, pandas as pd, json
from scipy.signal import butter, sosfiltfilt

EID = sys.argv[1] if len(sys.argv) > 1 else "logR129"
SP = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/"
PRE, WIN, STEP, F1, F2 = 120.0, 5.0, 1.0, 2.0, 10.0
BAZ = np.arange(0, 360, 2.0); VEL = np.arange(0.28, 0.46, 0.02)  # km/s
import pandas as _pd; _E = _pd.read_csv("/data/wsd01/ak287/source/epoch/env_store/events.csv").set_index("id")
FLOW = (float(_E.loc[EID, "lat"]), float(_E.loc[EID, "lon"])); SUMMIT = (46.8529, -121.7604)
SEIS = tuple(map(float, sys.argv[2].split(','))) if len(sys.argv) > 2 else FLOW

def baz_to(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360

def xy(ll):
    ll = np.asarray(ll, float); return np.c_[(ll[:, 1] - ll[:, 1].mean()) * 111.19 * np.cos(np.radians(ll[:, 0].mean())), (ll[:, 0] - ll[:, 0].mean()) * 111.19]

def delays(r):  # (nbaz, nvel, nel) arrival delay (s) for a plane wave coming FROM baz
    th = np.radians(BAZ)[:, None, None]; v = VEL[None, :, None]
    return -(r[None, None, :, 0] * np.sin(th) + r[None, None, :, 1] * np.cos(th)) / v

def fk(x, fs, r):
    """x (nel, n) -> times, semblance (nt, nbaz, nvel)"""
    n = int(WIN * fs); st = int(STEP * fs); tau = delays(r)
    f = np.fft.rfftfreq(n, 1 / fs); fb = (f >= F1) & (f <= F2); f = f[fb]
    ph = np.exp(2j * np.pi * f[None, None, None, :] * tau[..., None])  # (nb, nv, nel, nf)
    T, Sm = [], []
    tap = np.hanning(n)
    for i0 in range(0, x.shape[1] - n, st):
        X = np.fft.rfft(x[:, i0:i0 + n] * tap, axis=1)[:, fb]  # (nel, nf)
        num = (np.abs((ph * X[None, None]).sum(2)) ** 2).sum(-1); den = x.shape[0] * (np.abs(X) ** 2).sum()
        T.append(i0 / fs + WIN / 2 - PRE); Sm.append(num / den / x.shape[0])
    return np.array(T), np.array(Sm)

# ---- synthetic check: plane wave from 60 deg at 0.34 km/s on a real geometry
z = np.load(f"/data/wsd01/ak287/subtype/infra_scan/fstat/wave/{EID}.npz", allow_pickle=True)["sites"].item()
s0 = next(iter(z.values())); r0 = xy(s0["ll"]); fs = s0["fs"]; rng = np.random.default_rng(0)
src = sosfiltfilt(butter(4, [F1, F2], "bandpass", fs=fs, output="sos"), rng.standard_normal(int(60 * fs)))
th = np.radians(60); dl = -(r0[:, 0] * np.sin(th) + r0[:, 1] * np.cos(th)) / 0.34
tt = np.arange(len(src)) / fs; xs = np.array([np.interp(tt - d, tt, src) for d in dl]) + 0.2 * rng.standard_normal((len(dl), len(src)))
T, Sm = fk(np.c_[0.2 * rng.standard_normal((len(dl), int(PRE * fs))), xs], fs, r0); k = np.nanargmax(Sm.reshape(len(T), -1).max(1))
b, v = np.unravel_index(Sm[k].argmax(), Sm[k].shape); print(f"synthetic: true 60 deg 0.34 -> {BAZ[b]:.0f} deg {VEL[v]:.2f} km/s semblance {Sm[k].max():.2f}")

# ---- real data
rows = []; per = {}
for sta, s in z.items():
    x = np.asarray(s["x"], float); fs = float(s["fs"]); r = xy(s["ll"])
    x = sosfiltfilt(butter(4, [F1, min(F2, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x - x.mean(1, keepdims=True), axis=1)
    if np.any(np.std(x, 1) == 0): continue
    T, Sm = fk(x, fs, r); smax = Sm.reshape(len(T), -1).max(1)
    pw = np.array([np.mean(x[:, int((t - WIN / 2 + PRE) * fs):int((t + WIN / 2 + PRE) * fs)] ** 2) for t in T])
    noise = (T > -110) & (T < -20); snr = pw / np.median(pw[noise]); thr = np.quantile(smax[noise], 0.95)
    sig = (T > 15) & (T < 160) & (smax > thr) & (snr > 2.0)
    bi = [np.unravel_index(Sm[i].argmax(), Sm[i].shape) for i in range(len(T))]
    bz = np.array([BAZ[b] for b, v in bi]); vv = np.array([VEL[v] for b, v in bi])
    sig &= (vv >= 0.30) & (vv <= 0.42)
    fl = baz_to(s["lat"], s["lon"], *FLOW)
    row = dict(sta=sta, d_flow=round(float(s["d"]), 1), noise_q95=round(float(thr), 2), n_sig=int(sig.sum()), baz_flow=round(float(fl), 0))
    if sig.sum() >= 3:
        w = smax[sig] * np.log(snr[sig]); c = np.sum(w * np.exp(1j * np.radians(bz[sig]))) / w.sum()
        row.update(baz=round(float(np.degrees(np.angle(c)) % 360), 0), R=round(float(abs(c)), 2), sem=round(float(smax[sig].mean()), 2),
                   t_first=float(T[sig].min()), t_last=float(T[sig].max()), vel=round(float(np.median(vv[sig])), 2),
                   spread=round(float(np.degrees(np.sqrt(-2 * np.log(max(abs(c), 1e-6))))), 0))
        per[sta] = dict(lat=float(s["lat"]), lon=float(s["lon"]), baz=row["baz"], R=row["R"], n=int(sig.sum()), sem=row["sem"])
    rows.append(row)
    np.savez(SP + f"fk_{EID}_{sta}.npz", T=T, Sm=Sm.max(2), smax=smax, snr=snr, bz=bz, vv=vv, thr=thr)
R_ = pd.DataFrame(rows); print(R_.to_string(index=False))

# ---- triangulation
gla = np.arange(46.75, 46.97, 0.002); glo = np.arange(-121.92, -121.60, 0.0027); LA, LO = np.meshgrid(gla, glo, indexing="ij")
def km(la1, lo1, la2, lo2): return np.hypot((la1 - la2) * 111.19, (lo1 - lo2) * 111.19 * np.cos(np.radians(46.85)))
def tri(use):
    mis = np.zeros(LA.shape); W = 0
    for k in use:
        p = per[k]; pred = baz_to(p["lat"], p["lon"], LA, LO); d = np.radians((pred - p["baz"] + 180) % 360 - 180)
        w = p["R"] * np.log1p(p["n"]); mis += w * (1 - np.cos(d)); W += w
    return mis / W
good = [k for k in per if per[k]["R"] >= 0.5]
while True:  # robust: drop the worst array while its residual at the current best point exceeds 40 deg
    M = tri(good); j = np.unravel_index(M.argmin(), M.shape)
    res = {k: abs((baz_to(per[k]["lat"], per[k]["lon"], LA[j], LO[j]) - per[k]["baz"] + 180) % 360 - 180) for k in good}
    w = max(res, key=res.get)
    if res[w] <= 40 or len(good) <= 3: break
    print(f"outlier dropped: {w} (residual {res[w]:.0f} deg)"); good.remove(w)
print("arrays used:", good)
M = tri(good); j = np.unravel_index(M.argmin(), M.shape)
print(f"triangulated: {LA[j]:.4f},{LO[j]:.4f}  d_flow {km(LA[j], LO[j], *FLOW):.1f} km  d_seis {km(LA[j], LO[j], *SEIS):.1f} km  d_summit {km(LA[j], LO[j], *SUMMIT):.1f} km")
for nm, p in (("flow", FLOW), ("seis", SEIS), ("summit", SUMMIT)):
    jj = np.unravel_index(km(LA, LO, *p).argmin(), LA.shape)
    res = {k: round(float((baz_to(per[k]['lat'], per[k]['lon'], *p) - per[k]['baz'] + 180) % 360 - 180), 0) for k in good}
    print(f"  {nm}: misfit {M[jj]:.3f} (best {M[j]:.3f}) baz residuals {res}")
jk = []
for k in good:
    Mk = tri([g for g in good if g != k]); jj = np.unravel_index(Mk.argmin(), Mk.shape); jk.append((k, LA[jj], LO[jj]))
    print(f"  drop {k:5s}: {LA[jj]:.4f},{LO[jj]:.4f}  shift {km(LA[jj], LO[jj], LA[j], LO[j]):.1f} km")
json.dump(dict(per=per, best=[float(LA[j]), float(LO[j])], jk=[[a, float(b), float(c)] for a, b, c in jk]), open(SP + f"baz_{EID}.json", "w"), indent=1)
np.savez(SP + f"tri_{EID}.npz", M=M, LA=LA, LO=LO)
