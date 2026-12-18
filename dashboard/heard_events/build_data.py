"""Pack heard_profile results + basemaps for the Heard Surface Events page (9 Dec 2026).
  ~/miniconda3/envs/surface/bin/python dashboard/heard_events/build_data.py
Out: dashboard/heard_events/data.js (window.HEARD = {...})
"""
import json, io, base64, os
import numpy as np, pandas as pd
from PIL import Image
D = "/data/wsd01/ak287/subtype/infra_scan"; HERE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(f"{D}/heard_profile/result.json"))
F = pd.read_csv(f"{D}/heard_profile/fired.csv")
S = pd.read_csv("/data/wsd01/ak287/subtype/infra/stations.csv").drop_duplicates("sta")
SUM = (46.8528, -121.7604); KX = 111.2 * np.cos(np.radians(SUM[0])); HALF = 11.0   # km half-width of the map
def xy(lat, lon): return (np.asarray(lon) - SUM[1]) * KX, (np.asarray(lat) - SUM[0]) * 111.2
# basemap: DEM hillshade cropped to +-HALF km
z = np.load("/data/wsd01/ak287/locate/tune/dem.npz"); la, lo, H = z["lats"], z["lons"], z["z"]
if la[0] > la[-1]: la, H = la[::-1], H[::-1]
dl, dk = HALF / 111.2, HALF / KX
iy = (la >= SUM[0] - dl) & (la <= SUM[0] + dl); ix = (lo >= SUM[1] - dk) & (lo <= SUM[1] + dk)
h = H[np.ix_(iy, ix)]
img = Image.fromarray(h.astype(np.float32)); W = 520
h = np.asarray(img.resize((W, W), Image.BICUBIC), float)[::-1]          # north up
px = 2 * HALF * 1000 / W; gy, gx = np.gradient(h, px)
slope = np.arctan(np.hypot(gx, gy) * 1.4); aspect = np.arctan2(-gx, gy)
hs = np.clip(np.sin(np.radians(40)) * np.cos(slope) + np.cos(np.radians(40)) * np.sin(slope) * np.cos(np.radians(315) - aspect), 0, 1)
e = np.clip(h, 0, 4400) / 4400
def ramp(st, v): return np.stack([np.interp(v, [s[0] for s in st], [s[1][c] for s in st]) for c in range(3)], -1)
out = {}
for name, st, lo_, hi_ in (("light", [(0, (200, 208, 196)), (0.45, (210, 210, 200)), (0.62, (232, 235, 238)), (1, (252, 253, 255))], 0.6, 1.06),
                           ("dark", [(0, (30, 37, 40)), (0.45, (44, 50, 54)), (0.62, (70, 78, 86)), (1, (120, 130, 142))], 0.5, 1.2)):
    im = ramp(st, e) * (lo_ + (hi_ - lo_) * hs)[..., None]
    c = (np.floor(h / 500) != np.floor(np.roll(h, 1, 0) / 500)) | (np.floor(h / 500) != np.floor(np.roll(h, 1, 1) / 500))
    im[c] *= 0.9 if name == "light" else 1.15
    b = io.BytesIO(); Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(b, "JPEG", quality=80, optimize=True)
    out[name] = "data:image/jpeg;base64," + base64.b64encode(b.getvalue()).decode()
x, y = xy(F.lat, F.lon)
ev = [[round(float(a), 2), round(float(b), 2), t, round(float(m), 2)] for a, b, t, m in zip(x, y, F.t, F.M)]
sx, sy = xy(S.lat.astype(float), S.lon.astype(float))
arrays = [[s, round(float(a), 2), round(float(b), 2)] for s, a, b in zip(S.sta, sx, sy) if abs(a) < HALF * 1.6 and abs(b) < HALF * 1.6]
keep = ["n", "all", "span", "year", "month", "season", "hour", "sector", "elev", "dist", "M", "snow72", "rain72", "tmax24", "wind24",
        "weather_high_minus_low", "trend_2021_2025_per_yr", "monthly"]
data = dict(R={k: R[k] for k in keep}, events=ev, arrays=arrays, half=HALF, base=out)
open(os.path.join(HERE, "data.js"), "w").write("window.HEARD=" + json.dumps(data, separators=(",", ":")) + ";")
print(len(ev), "events", len(arrays), "arrays in view", os.path.getsize(os.path.join(HERE, "data.js")) // 1024, "KB")
