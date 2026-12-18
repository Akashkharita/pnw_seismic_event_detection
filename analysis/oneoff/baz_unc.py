import numpy as np, json, runpy, sys, io, contextlib
b = json.load(open('baz_logR129.json')); per = {k: v for k, v in b['per'].items() if k != 'KAUT'}
def baz_to(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360
def km(la1, lo1, la2, lo2): return np.hypot((la1 - la2) * 111.19, (lo1 - lo2) * 111.19 * np.cos(np.radians(46.85)))
gla = np.arange(46.80, 46.95, 0.0005); glo = np.arange(-121.88, -121.68, 0.0007); LA, LO = np.meshgrid(gla, glo, indexing="ij")
dem = np.load("/data/wsd01/ak287/locate/tune/dem.npz")
from scipy.interpolate import RegularGridInterpolator
Z = RegularGridInterpolator((dem["lats"], dem["lons"]), dem["z"])
for sig in (5.0, 8.0):
    chi = sum((((baz_to(p['lat'], p['lon'], LA, LO) - p['baz'] + 180) % 360 - 180) / sig) ** 2 for p in per.values())
    j = np.unravel_index(chi.argmin(), chi.shape); reg = chi <= chi.min() + 4.61
    d = km(LA[reg], LO[reg], LA[j], LO[j])
    print(f"sigma {sig}: best {LA[j]:.4f},{LO[j]:.4f} elev {Z([[LA[j], LO[j]]])[0]:.0f} m chi2min {chi.min():.2f}; 90% region lat {LA[reg].min():.4f}-{LA[reg].max():.4f} lon {LO[reg].min():.4f}-{LO[reg].max():.4f} area {reg.sum()*0.0556*0.0533:.1f} km2 max radius {d.max():.1f} km")
    for nm, p in (("flow", (46.8642, -121.7807)), ("seis", (46.8780, -121.7661)), ("summit", (46.8529, -121.7604))):
        jj = np.unravel_index(km(LA, LO, *p).argmin(), LA.shape); print(f"   {nm}: dchi2 {chi[jj]-chi.min():.2f} inside90={chi[jj] <= chi.min() + 4.61}")
    np.savez(f'baz_chi_{int(sig)}.npz', chi=chi, LA=LA, LO=LO)
# travel-time consistency at the baz location
sys.argv = ['x', 'logR129']
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path('loc_infra.py')
L, snr = g['L'], g['snr']; use = snr > 2.0
la0, lo0 = 46.8740, -121.7796; r = g['r_at'](la0, lo0)
for c in (0.32, 0.33, 0.34, 0.35):
    best = max((L[use][np.arange(use.sum()), np.clip(np.round((t0 + r[use] / c + 110) / 0.5).astype(int), 0, L.shape[1] - 1)].mean(), t0) for t0 in np.arange(0, 45, 1.0))
    print(f"BP at baz location c={c}: stack {best[0]:.2f} at t0=+{best[1]:.0f}s (grid max 1.01)")
