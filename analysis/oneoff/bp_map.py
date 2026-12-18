import numpy as np, runpy, sys, io, contextlib
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
sys.argv = ['x', 'logR129']
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path('loc_infra.py')
L, R, snr, km, LA, LO, ZS, FLOW, SUMMIT, alat, alon, sta = [g[k] for k in ('L','R','snr','km','LA','LO','ZS','FLOW','SUMMIT','alat','alon','sta')]
use = snr > 2.0; Lu = L[use]; n = use.sum(); DT = 0.5
SEIS = (46.8780, -121.7661)
M = np.full(LA.shape, -1.0); T = np.zeros(LA.shape); arc = []
for c in np.arange(0.31, 0.361, 0.01):
    for t0 in np.arange(5, 45.1, 1.0):
        idx = np.clip(np.round((t0 + R[..., use] / c + 110) / DT).astype(int), 0, L.shape[1] - 1)
        v = Lu[np.arange(n), idx].mean(-1); b = v > M; M[b] = v[b]; T[b] = t0
        if abs(c - 0.34) < 1e-6 and t0 % 5 == 0:
            j = np.unravel_index(v.argmax(), v.shape); arc.append((t0, LA[j], LO[j]))
def at(p): return np.unravel_index(km(LA, LO, *p).argmin(), LA.shape)
pct = lambda p: (M < M[at(p)]).mean() * 100
print(f"max {M.max():.2f}; flow-log {M[at(FLOW)]:.2f} (pct {pct(FLOW):.0f}, best t0 {T[at(FLOW)]:.0f}); seis-amp {M[at(SEIS)]:.2f} (pct {pct(SEIS):.0f}, best t0 {T[at(SEIS)]:.0f}); summit {M[at(SUMMIT)]:.2f} (pct {pct(SUMMIT):.0f})")
thr = np.quantile(M, 0.95); print("top-5%% region lat %.3f-%.3f lon %.3f-%.3f" % (LA[M >= thr].min(), LA[M >= thr].max(), LO[M >= thr].min(), LO[M >= thr].max()))
dem = np.load("/data/wsd01/ak287/locate/tune/dem.npz"); la, lo, H = dem["lats"], dem["lons"], dem["z"]
fig, ax = plt.subplots(1, 2, figsize=(13, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
a = ax[0]; ext = [LO.min(), LO.max(), LA.min(), LA.max()]
m = (la >= LA.min()) & (la <= LA.max()); k = (lo >= LO.min()) & (lo <= LO.max())
hs = LightSource(315, 45).hillshade(H[np.ix_(m, k)], vert_exag=0.05)
a.imshow(hs, cmap="gray", extent=[lo[k].min(), lo[k].max(), la[m].min(), la[m].max()], origin="lower", aspect=1 / np.cos(np.radians(46.85)))
im = a.contourf(LO, LA, M, levels=np.linspace(np.quantile(M, 0.5), M.max(), 11), cmap="magma", alpha=0.55)
a.contour(LO, LA, M, levels=[thr], colors="w", linewidths=1.5)
a.contour(lo[k], la[m], H[np.ix_(m, k)], levels=[2000, 3000, 4000], colors="k", linewidths=0.4, alpha=0.5)
A = np.array(arc); a.plot(A[:, 2], A[:, 1], "-o", color="cyan", ms=4, lw=1.2)
for t0, y, x in arc: a.annotate(f"+{t0:.0f}s", (x, y), xytext=(4, 2), textcoords="offset points", color="cyan", fontsize=8)
a.plot(*FLOW[::-1], "*", ms=16, mec="k", mfc="yellow"); a.annotate("flow log", FLOW[::-1], xytext=(6, -10), textcoords="offset points", fontsize=9, color="yellow")
a.plot(*SEIS[::-1], "s", ms=10, mec="k", mfc="lime"); a.annotate("seismic amplitude fit", SEIS[::-1], xytext=(6, 4), textcoords="offset points", fontsize=9, color="lime")
a.plot(*SUMMIT[::-1], "^", ms=9, mec="k", mfc="w")
a.set_xlim(LO.min(), LO.max()); a.set_ylim(LA.min(), LA.max())
a.set_title("logR129 infrasound back-projection (max over t0 +5…+45 s, c 0.31–0.36 km/s)\nwhite = top 5%; cyan = best spot for each origin time (c 0.34)", fontsize=9)
plt.colorbar(im, ax=a, shrink=0.7, label="mean log-SNR at predicted arrival")
b = ax[1]; d = np.hypot((alat - SUMMIT[0]) * 111.19, (alon - SUMMIT[1]) * 76)
b.scatter((alon - SUMMIT[1]) * 76, (alat - SUMMIT[0]) * 111.19, c=np.where(use, "tab:orange", "0.6"), s=40, zorder=3)
for s, x, y in zip(sta, (alon - SUMMIT[1]) * 76, (alat - SUMMIT[0]) * 111.19): b.annotate(s.split(".")[1], (x, y), xytext=(3, 3), textcoords="offset points", fontsize=8)
b.plot(0, 0, "^k"); b.plot(*((SEIS[1]-SUMMIT[1])*76, (SEIS[0]-SUMMIT[0])*111.19), "s", mfc="lime", mec="k")
b.set_aspect(1); b.grid(alpha=0.3); b.set_xlabel("km east of summit"); b.set_ylabel("km north of summit")
b.set_title("array geometry (orange = signal used): all on W/SW side\n→ distance from arrays is resolved, position along the arc is not", fontsize=9)
plt.tight_layout(); plt.savefig("logR129_infra_loc.png", dpi=120)
