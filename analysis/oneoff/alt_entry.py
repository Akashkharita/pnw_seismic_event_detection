"""Turn baz_<EID>.json into a gallery alt_locs entry (best point, 90% region for 5 deg azimuth error, rays)."""
import sys, json, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.interpolate import RegularGridInterpolator
EID, DROP, NOTE = sys.argv[1], sys.argv[2].split(",") if sys.argv[2] else [], sys.argv[3]
SUM = (46.8528, -121.7604); KX = 111.2 * np.cos(np.radians(SUM[0])); SIG = 5.0
import pandas as pd; E = pd.read_csv("/data/wsd01/ak287/source/epoch/env_store/events.csv").set_index("id"); FLOW = (E.loc[EID, "lat"], E.loc[EID, "lon"])
per = json.load(open(f"baz_{EID}.json"))["per"]
def baz_to(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360
def km(la1, lo1, la2, lo2): return np.hypot((la1 - la2) * 111.19, (lo1 - lo2) * 111.19 * np.cos(np.radians(46.85)))
LA, LO = np.meshgrid(np.arange(46.78, 46.95, 0.0005), np.arange(-121.90, -121.64, 0.0007), indexing="ij")
use = {k: v for k, v in per.items() if k not in DROP and v["R"] >= 0.5}
chi = sum((((baz_to(p["lat"], p["lon"], LA, LO) - p["baz"] + 180) % 360 - 180) / SIG) ** 2 for p in use.values())
j = np.unravel_index(chi.argmin(), chi.shape); la0, lo0 = float(LA[j]), float(LO[j]); reg = chi <= chi.min() + 4.61
dem = np.load("/data/wsd01/ak287/locate/tune/dem.npz"); Z = RegularGridInterpolator((dem["lats"], dem["lons"]), dem["z"])
seg = max(plt.contour(LO, LA, chi, levels=[chi.min() + 4.61]).allsegs[0], key=len); seg = seg[::max(1, len(seg) // 80)]
fj = np.unravel_index(km(LA, LO, *FLOW).argmin(), LA.shape)
print(f"{EID}: best {la0:.4f},{lo0:.4f} elev {Z([[la0, lo0]])[0]:.0f} m; 90% region {reg.sum()*0.0556*0.0533:.1f} km2, lat {LA[reg].min():.3f}-{LA[reg].max():.3f} lon {LO[reg].min():.3f}-{LO[reg].max():.3f}; d_flow {km(la0, lo0, *FLOW):.2f} km; flow-log inside: {bool(reg[fj])} (dchi2 {chi[fj]-chi.min():.2f})")
P = "/home/ak287/pnw_seismic_event_detection/dashboard/ref_gallery/alt_locs.json"; A = json.load(open(P))
A[EID] = dict(lat=round(la0, 4), lon=round(lo0, 4), elev=int(round(float(Z([[la0, lo0]])[0]), -1)), x=round((lo0 - SUM[1]) * KX, 2), y=round((la0 - SUM[0]) * 111.2, 2),
              d_flow=round(float(km(la0, lo0, *FLOW)), 1), region=[[round(float((lo - SUM[1]) * KX), 2), round(float((la - SUM[0]) * 111.2), 2)] for lo, la in seg],
              rays=[dict(sta=k, x=round((v["lon"] - SUM[1]) * KX, 2), y=round((v["lat"] - SUM[0]) * 111.2, 2), baz=v["baz"], used=k in use) for k, v in per.items()],
              method="infrasound back-azimuth triangulation", note=NOTE)
json.dump(A, open(P, "w"), indent=1)
