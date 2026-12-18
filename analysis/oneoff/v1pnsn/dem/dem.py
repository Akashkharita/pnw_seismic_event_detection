"""Elevation grid over a lat/lon box from AWS terrain tiles (terrarium PNGs), for the v1pnsn map figures.

grid(lat0, lat1, lon0, lon1, z) returns elevation (m) on a regular lat/lon grid that spans exactly the box, north row
first (plot with origin="upper"). z is the tile zoom (10 = ~150 m, 12 = ~38 m at 47 N). Tiles are cached next to this
file in tiles/.

Rewritten 18 Dec 2026: the original module was lost with the temporary working folder; same tile source and
interface as the calls in ch1_figs.py, ch10_maps.py, ch12_s*.py and ch13_s1.py.
"""
import io, math, os
import numpy as np

CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "tiles")
URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"


def _tile(z, x, y):
    p = os.path.join(CACHE, f"{z}_{x}_{y}.npy")
    if os.path.exists(p):
        return np.load(p)
    import requests
    from PIL import Image
    a = np.asarray(Image.open(io.BytesIO(requests.get(URL.format(z=z, x=x, y=y), timeout=60).content)).convert("RGB"), np.float64)
    h = (a[..., 0] * 256 + a[..., 1] + a[..., 2] / 256 - 32768).astype(np.float32)
    os.makedirs(CACHE, exist_ok=True); np.save(p, h)
    return h


def grid(lat0, lat1, lon0, lon1, z=12):
    n = 2 ** z
    fx = lambda lon: (lon + 180) / 360 * n
    fy = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n
    x0, x1, y0, y1 = int(fx(lon0)), int(fx(lon1)), int(fy(lat1)), int(fy(lat0))
    H = np.zeros(((y1 - y0 + 1) * 256, (x1 - x0 + 1) * 256), np.float32)
    for ix in range(x0, x1 + 1):
        for iy in range(y0, y1 + 1):
            H[(iy - y0) * 256:(iy - y0 + 1) * 256, (ix - x0) * 256:(ix - x0 + 1) * 256] = _tile(z, ix, iy)
    # resample the Web-Mercator mosaic onto a regular lat/lon grid at about the tile resolution
    ny = max(2, int(round((fy(lat0) - fy(lat1)) * 256))); nx = max(2, int(round((fx(lon1) - fx(lon0)) * 256)))
    lats = np.linspace(lat1, lat0, ny); lons = np.linspace(lon0, lon1, nx)
    r = np.clip(((np.array([fy(v) for v in lats]) - y0) * 256).astype(int), 0, H.shape[0] - 1)
    c = np.clip(((fx(lons) - x0) * 256).astype(int), 0, H.shape[1] - 1)
    return H[np.ix_(r, c)]
