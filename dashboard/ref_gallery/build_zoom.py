"""High-resolution map layers for the gallery's zoomable map (10 Dec 2026).

Inner box +-ZK km around the summit, on the gallery's local frame (x = (lon - SUM lon) * KX, y = (lat - SUM lat) * 111.2,
north up), PX pixels a side:
  terrain  USGS 3DEP 1/3 arc-second (~10 m) DEM from the National Map ImageServer -> shaded relief, light and dark
  steep    the same relief with slopes >= 40 deg tinted (steep rock walls: where rockfalls start)
  sat      Sentinel-2 L2A true colour (10 m), the clearest late-summer scene from the Earth Search STAC (no login)
Out: dashboard/ref_gallery/zoom/{terrain_light,terrain_dark,steep_light,steep_dark,sat}.jpg + zoom/meta.json
  ~/miniconda3/envs/surface/bin/python dashboard/ref_gallery/build_zoom.py
"""
import os, io, json, urllib.request
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "zoom")
SUM = (46.8528, -121.7604); KX = 111.2 * np.cos(np.radians(SUM[0]))
ZK, PX = 8.0, 1600                                  # +-8 km, 10 m per pixel
LAT1, LAT0 = SUM[0] + ZK / 111.2, SUM[0] - ZK / 111.2
LON0, LON1 = SUM[1] - ZK / KX, SUM[1] + ZK / KX
STAC = "https://earth-search.aws.element84.com/v1"


def dem():
    p = os.path.join(OUT, "dem10.npy")
    if os.path.exists(p):
        return np.load(p)
    url = ("https://elevation.nationalmap.gov/arcgis/rest/services/3DEPElevation/ImageServer/exportImage?"
           f"bbox={LON0},{LAT0},{LON1},{LAT1}&bboxSR=4326&imageSR=4326&size={PX},{PX}&format=tiff&pixelType=F32"
           "&interpolation=RSP_BilinearInterpolation&f=image")
    import rasterio
    with rasterio.MemoryFile(urllib.request.urlopen(url, timeout=300).read()) as m, m.open() as src:
        z = src.read(1).astype(np.float32)
    np.save(p, z); return z


def relief(z):
    px = 2 * ZK * 1000 / PX; gy, gx = np.gradient(z, px); gy = -gy           # rows run north -> south
    slope = np.degrees(np.arctan(np.hypot(gx, gy))); aspect = np.arctan2(-gx, -gy)
    hs = np.clip(np.sin(np.radians(40)) * np.cos(np.radians(slope)) + np.cos(np.radians(40)) * np.sin(np.radians(slope))
                 * np.cos(np.radians(315) - aspect), 0, 1)
    return slope, hs


def ramp(stops, v):
    return np.stack([np.interp(v, [s[0] for s in stops], [s[1][c] for s in stops]) for c in range(3)], -1)


def save(a, name, q=82):
    Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(os.path.join(OUT, name), "JPEG", quality=q, optimize=True)


def sentinel():
    import rasterio
    from rasterio.warp import reproject, Resampling
    from rasterio.transform import from_bounds
    from pystac_client import Client
    items = list(Client.open(STAC).search(collections=["sentinel-2-l2a"], bbox=[LON0, LAT0, LON1, LAT1],
                                           datetime="2021-08-01/2025-09-30", query={"eo:cloud_cover": {"lt": 3}}, max_items=400).items())
    items = [i for i in items if i.datetime.month in (8, 9)]
    dst_t = from_bounds(LON0, LAT0, LON1, LAT1, PX, PX); sm_t = from_bounds(LON0, LAT0, LON1, LAT1, PX // 4, PX // 4)
    days = {}
    for i in items:
        days.setdefault(str(i.datetime.date()), []).append(i)                  # one date = one pass, several MGRS tiles

    def mosaic(its, asset, shape, tr, rs):
        out = np.zeros(shape, np.float32)
        for it in its:
            with rasterio.open(it.assets[asset].href) as s:
                a = np.zeros(shape, np.float32)
                reproject(rasterio.band(s, 1), a, dst_transform=tr, dst_crs="EPSG:4326", resampling=rs)
            out = np.where(out == 0, a, out)
        return out
    best = None
    for d, its in sorted(days.items(), key=lambda kv: np.mean([i.properties["eo:cloud_cover"] for i in kv[1]]))[:10]:
        scl = mosaic(its, "scl", (PX // 4, PX // 4), sm_t, Resampling.nearest)
        bad = np.isin(scl, [0, 3, 8, 9, 10]).mean(); snow = (scl == 11).mean()
        print(d, [i.id.split("_")[1] for i in its], f"cloud/nodata {bad:.3f} snow {snow:.3f}", flush=True)
        if best is None or bad * 3 + snow < best[0]:
            best = (bad * 3 + snow, d, its)
    _, d, its = best
    rgb = [mosaic(its, b, (PX, PX), dst_t, Resampling.bilinear) for b in ("red", "green", "blue")]
    rgb = np.stack(rgb, -1) / 10000.0
    img = 255 * np.clip(rgb / 0.95, 0, 1) ** (1 / 2.0)                           # sqrt stretch: snow keeps texture, rock stays readable
    save(img, "sat.jpg", 85)
    return d, ",".join(i.id for i in its)


def main():
    os.makedirs(OUT, exist_ok=True)
    z = dem(); slope, hs = relief(z); e = np.clip(z, 0, 4400) / 4400
    light = [(0, (200, 208, 196)), (0.45, (210, 210, 200)), (0.62, (232, 235, 238)), (1, (252, 253, 255))]
    dark = [(0, (30, 37, 40)), (0.45, (44, 50, 54)), (0.62, (70, 78, 86)), (1, (120, 130, 142))]
    c100 = np.floor(z / 100); cl = (c100 != np.roll(c100, 1, 0)) | (c100 != np.roll(c100, 1, 1))
    c500 = np.floor(z / 500); cl5 = (c500 != np.roll(c500, 1, 0)) | (c500 != np.roll(c500, 1, 1))
    for name, st, a, b, f in (("light", light, 0.55, 1.08, 0.93), ("dark", dark, 0.45, 1.25, 1.12)):
        im = ramp(st, e) * (a + (b - a) * hs)[..., None]
        im[cl] *= f; im[cl5] *= f * f
        save(im, f"terrain_{name}.jpg")
        st_ = im.copy(); w = np.clip((slope - 35) / 15, 0, 1)[..., None]          # 35 deg -> 0, 50 deg -> full tint
        tint = np.array([196, 84, 44]) if name == "light" else np.array([232, 128, 84])
        st_ = st_ * (1 - 0.65 * w) + tint * (a + (b - a) * hs)[..., None] * 0.65 * w
        save(st_, f"steep_{name}.jpg")
    date, sid = sentinel()
    meta = dict(half=ZK, px=PX, sat_date=date, sat_id=sid, dem="USGS 3DEP 1/3 arc-second (~10 m)",
                steep_deg=[35, 50], frac_steep=round(float((slope >= 40).mean()), 3))
    json.dump(meta, open(os.path.join(OUT, "meta.json"), "w"), indent=1)
    print(meta, {f: os.path.getsize(os.path.join(OUT, f)) // 1024 for f in os.listdir(OUT) if f.endswith(".jpg")}, "ZOOM_DONE")


if __name__ == "__main__":
    main()
