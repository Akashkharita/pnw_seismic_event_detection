"""Glacier outlines for the big-picture page (dashboard/big_picture): every glacier on Mount Rainier, and real outlines
from three surveys for the shrinking-ice animation.

  1970  GLIMS, Portland State University outlines dated 1970-09-09 (subm_id 744)        data/glacier_outlines/glims
  2015  NPS 2015 glacier inventory (Beason 2017)                                         data/glacier_outlines/nps2015
  2021  NPS 2021 glacier inventory (Beason et al. 2023)                                  data/glacier_outlines/nps2021
  (SOURCES.txt there gives the download links.)

Polygons are moved to km east/north of the summit (same frame as the event map), simplified (Douglas-Peucker,
TOL km) and rounded to 10 m. Areas are summed from the files themselves, so they differ slightly from the report
totals (the reports are what the page's numbers cite). Also writes a basemap crop of +-R km.

Needs pyshp and pyproj (pip install pyshp pyproj). Run from the repo root:
    ~/miniconda3/envs/surface/bin/python dashboard/big_picture/export_glaciers.py
"""
import json, math, collections
import numpy as np
import shapefile
from pyproj import Transformer
from PIL import Image

G, OUT = "data/glacier_outlines", "dashboard/big_picture/data"
SLAT, SLON = 46.85194, -121.76009
KX, KY, R, TOL = 111.32 * math.cos(math.radians(46.85194)), 110.57, 13, 0.02
utm = Transformer.from_crs("EPSG:26910", "EPSG:4326", always_xy=True)


def to_km(lon, lat):
    return (np.asarray(lon) - SLON) * KX, (np.asarray(lat) - SLAT) * KY


def dp(pts, tol):
    """Douglas-Peucker on an (n, 2) array."""
    if len(pts) < 3:
        return pts
    a, b = pts[0], pts[-1]
    ab = b - a
    n = np.hypot(*ab)
    d = np.abs(np.cross(ab, pts - a)) / n if n > 0 else np.hypot(*(pts - a).T)
    i = int(np.argmax(d))
    if d[i] > tol:
        return np.vstack([dp(pts[:i + 1], tol)[:-1], dp(pts[i:], tol)])
    return np.array([a, b])


def ring(xy):
    p = dp(np.asarray(xy, float), TOL)
    return np.round(p, 2).tolist() if len(p) >= 3 else None


def shp(path, name_f, type_f):
    out = []
    for sr in shapefile.Reader(path).iterShapeRecords():
        pts, parts = sr.shape.points, list(sr.shape.parts) + [len(sr.shape.points)]
        rings = []
        for a, b in zip(parts[:-1], parts[1:]):
            lon, lat = utm.transform(*np.asarray(pts[a:b]).T)
            r = ring(np.column_stack(to_km(lon, lat)))
            if r: rings.append(r)
        rec = sr.record.as_dict()
        out.append(dict(n=rec[name_f] or "", t=rec[type_f], a=round(rec["Area_m2"] / 1e6, 4), r=rings))
    return out


def glims(sub):
    d = json.load(open(f"{G}/glims/glims_rainier_bbox.geojson"))
    out = []
    for f in d["features"]:
        p = f["properties"]
        if p["subm_id"] != sub:
            continue
        g = f["geometry"]
        polys = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
        rings = [r for poly in polys for r in [ring(np.column_stack(to_km(*np.asarray(c).T))) for c in poly] if r]
        nm = p["glac_name"] if p["glac_name"] not in (None, "WA") else ""
        out.append(dict(n=nm, t="Glacier", a=round(p["db_area"], 4), r=rings))
    return out


S = {"2021": shp(f"{G}/nps2021/MORA_Glaciers_Sep2021_TK20230405.shp", "FullName", "FeatType_1"),
     "2015": shp(f"{G}/nps2015/2015_glacier_inventory.shp", "FullName", "FeatType"),
     "1970": glims(744)}
debris = shp(f"{G}/nps2015/2015_debris_cover.shp", "LongName", "FeatType")

# per-glacier areas (named glaciers), and a label point = centroid of the largest 2021 ring of each name
areas = collections.defaultdict(dict)
for y, F in S.items():
    for f in F:
        if f["n"]:
            areas[f["n"].replace(" WA", "")][y] = round(areas[f["n"].replace(" WA", "")].get(y, 0) + f["a"], 3)
lab = {}
for f in S["2021"]:
    if f["n"] and f["t"] == "Glacier" and f["r"]:
        big = max(f["r"], key=len)
        if f["n"] not in lab or f["a"] > lab[f["n"]][2]:
            lab[f["n"]] = (*np.round(np.mean(big, axis=0), 2).tolist(), f["a"])
tot = {y: dict(all=round(sum(f["a"] for f in F), 2), glacier=round(sum(f["a"] for f in F if f["t"] == "Glacier"), 2), n=len(F))
       for y, F in S.items()}

# basemap crop, same projection as export_data.py
Z, X0, Y0 = 11, 327, 718; WORLD = 256 * 2 ** Z
mx = lambda lon: (lon + 180) / 360 * WORLD - X0 * 256
my = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * WORLD - Y0 * 256
box = (mx(SLON - R / KX), my(SLAT + R / KY), mx(SLON + R / KX), my(SLAT - R / KY))
for nm in ("light", "dark"):
    Image.open(f"dashboard/web/basemap_{nm}.jpg").crop(tuple(round(x) for x in box)).resize((700, 700), Image.LANCZOS) \
        .save(f"{OUT}/gl_basemap_{nm}.jpg", quality=74, optimize=True, progressive=True)

json.dump(dict(R=R, surveys=S, debris=debris, areas=areas, labels={k: v[:2] for k, v in lab.items()}, totals=tot),
          open(f"{OUT}/glaciers.json", "w"), separators=(",", ":"))
print({y: (t, sum(len(r) for f in S[y] for r in f["r"])) for y, t in tot.items()}, len(lab), "labels")
