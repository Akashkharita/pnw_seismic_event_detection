"""Where on Rainier the ice was lost: glacier area by elevation band and by flank, 1970 / 2015 / 2021, for the
big-picture page (dashboard/big_picture, section 1a).

  DEM       AWS Terrain Tiles (terrarium encoding, zoom Z; in the US built from USGS 3DEP/NED), cached in
            data/glacier_outlines/dem_z{Z}.npy. Modern surface: ice lost since 1970 is assigned the elevation of the
            ground (or remaining ice) today, which is lower than the 1970 ice surface by the thinning since.
  outlines  dashboard/big_picture/data/glaciers.json (export_glaciers.py), km east/north of the summit.
  output    dashboard/big_picture/data/hypsometry.json: area (km2) per BAND m elevation band and per 45-degree flank
            sector (direction from the summit), per survey year.

Run from the repo root (after export_glaciers.py):
    ~/miniconda3/envs/surface/bin/python dashboard/big_picture/export_hypsometry.py
"""
import os, io, json, math
import numpy as np, requests
from PIL import Image
from matplotlib.path import Path

Z, BAND = 13, 100
SLAT, SLON = 46.85194, -121.76009
KX, KY = 111.32 * math.cos(math.radians(SLAT)), 110.57
GL = json.load(open("dashboard/big_picture/data/glaciers.json"))
R = GL["R"]
CACHE = f"data/glacier_outlines/dem_z{Z}.npy"

n = 2 ** Z
tx = lambda lon: (lon + 180) / 360 * n
ty = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
x0, x1 = int(tx(SLON - R / KX)), int(tx(SLON + R / KX))
y0, y1 = int(ty(SLAT + R / KY)), int(ty(SLAT - R / KY))
if os.path.exists(CACHE):
    H = np.load(CACHE)
else:
    H = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
    for ix in range(x0, x1 + 1):
        for iy in range(y0, y1 + 1):
            r = requests.get(f"https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{Z}/{ix}/{iy}.png", timeout=60)
            a = np.asarray(Image.open(io.BytesIO(r.content)).convert("RGB"), np.float64)
            H[(iy - y0) * 256:(iy - y0 + 1) * 256, (ix - x0) * 256:(ix - x0 + 1) * 256] = a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768
    np.save(CACHE, H)

# pixel centres -> lon/lat -> km from the summit
cols = x0 + (np.arange(H.shape[1]) + .5) / 256
rows = y0 + (np.arange(H.shape[0]) + .5) / 256
lon = cols / n * 360 - 180
lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * rows / n))))
X, Y = np.meshgrid((lon - SLON) * KX, (lat - SLAT) * KY)
px_m = 156543.03392 * math.cos(math.radians(SLAT)) / 2 ** Z            # ground size of one pixel
pa = (px_m / 1000) ** 2                                                    # km2 per pixel
inside = (np.abs(X) < R) & (np.abs(Y) < R)
pts = np.column_stack([X[inside], Y[inside]])
Hin = H[inside]
sector = ((np.degrees(np.arctan2(X[inside], Y[inside])) + 22.5) % 360 // 45).astype(int)   # 0 = N, 1 = NE, ...

def mask(feats):
    """Pixels inside any polygon; rings within one feature combine even-odd (holes = nunataks)."""
    m = np.zeros(len(pts), bool)
    for f in feats:
        fm = np.zeros(len(pts), bool)
        for r in f["r"]:
            fm ^= Path(np.asarray(r)).contains_points(pts)
        m |= fm
    return m

bands = np.arange(600, 4500, BAND)
out = dict(band=BAND, edges=bands.tolist(), z=Z, px_m=round(px_m, 1), years={})
for yr in ("1970", "2015", "2021"):
    m = mask(GL["surveys"][yr])
    h = np.histogram(Hin[m], bins=np.append(bands, bands[-1] + BAND))[0] * pa
    s = np.bincount(sector[m], minlength=8) * pa
    out["years"][yr] = dict(total=round(float(m.sum() * pa), 2), band=np.round(h, 3).tolist(), sector=np.round(s, 3).tolist(),
                            # area below / above 2000 m, for the text
                            below2000=round(float((Hin[m] < 2000).sum() * pa), 2))
    print(yr, out["years"][yr]["total"], "km2 (outline-file total", GL["totals"][yr]["all"], ")")
json.dump(out, open("dashboard/big_picture/data/hypsometry.json", "w"), separators=(",", ":"))
y = out["years"]
for i, b in enumerate(bands):
    a0, a1 = y["1970"]["band"][i], y["2021"]["band"][i]
    if a0 > .2: print(b, round(a0, 2), round(a1, 2), f"{100 * (a1 / a0 - 1):.0f}%")
print("sectors 1970", y["1970"]["sector"], "\n        2021", y["2021"]["sector"])
