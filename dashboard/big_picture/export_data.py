"""Numbers for the big-picture page (dashboard/big_picture): when and where Rainier's surface events happen, from the
catalogs we have now. Both are PRELIMINARY: they carry the label problems the progress report fixes.

  time   data/catalog_v2/events.csv (1.55M events, 2010-2025, labels eq/px/su from the v3 station vote): counts per
         class by year x month, by local hour (US/Pacific) in summer (Jun-Sep) and winter (Dec-Mar), and per year the
         number of distinct stations and the median stations per event (detection completeness changes with these).
  space  data/catalog_output/enveloc_located_all_relabeled.csv (older catalog, 128k su/px located by envelope
         amplitudes, tie-fixed labels): su density on a 0.5 km grid within +-R km of the summit, all year / summer /
         winter, and su counts per month in three distance bands.
  map    a +-R km crop of the atlas basemap (dashboard/web/basemap_*.jpg), same projection as export_story.py.

Run from the repo root:  ~/miniconda3/envs/surface/bin/python dashboard/big_picture/export_data.py
"""
import json, math
import numpy as np, pandas as pd
from PIL import Image

OUT = "dashboard/big_picture/data"
SLAT, SLON = 46.85194, -121.76009
KX, KY, R, CELL = 111.32 * math.cos(math.radians(46.85194)), 110.57, 12, 0.5
SUMMER, WINTER = [6, 7, 8, 9], [12, 1, 2, 3]
CL = ["eq", "px", "su"]

# --- time: catalog v2
v = pd.read_csv("data/catalog_v2/events.csv", usecols=["t", "label", "stations", "n_sta"])
v["t"] = pd.to_datetime(v.t, utc=True, format="ISO8601")
v["year"], v["month"] = v.t.dt.year, v.t.dt.month
lt = v.t.dt.tz_convert("US/Pacific")
v["hour"] = lt.dt.hour
v = v[v.year.between(2010, 2025)]
ym = {c: v[v.label == c].groupby(["year", "month"]).size().unstack(fill_value=0).reindex(columns=range(1, 13), fill_value=0)
      for c in CL}
years = sorted(v.year.unique().tolist())
hours = {c: {s: np.bincount(v[(v.label == c) & v.month.isin(m)].hour, minlength=24).tolist()
             for s, m in (("summer", SUMMER), ("winter", WINTER))} for c in CL}
sta = v.groupby("year").agg(n_sta_med=("n_sta", "median"),
                            n_stations=("stations", lambda s: len({x for r in s for x in r.split(",")})))
time = dict(years=years, ym={c: ym[c].reindex(years, fill_value=0).values.tolist() for c in CL}, hours=hours,
            n_stations=sta.n_stations.astype(int).tolist(), n_sta_med=sta.n_sta_med.round(1).tolist(),
            n=int(len(v)), per_class={c: int((v.label == c).sum()) for c in CL})

# --- space: located catalog (su only)
d = pd.read_csv("data/catalog_output/enveloc_located_all_relabeled.csv",
                usecols=["rounded_start", "month", "year", "final_class", "enveloc_latitude", "enveloc_longitude", "dist_from_summit_km"])
su = d[d.final_class == "su"].copy()
su["x"], su["y"] = (su.enveloc_longitude - SLON) * KX, (su.enveloc_latitude - SLAT) * KY
edges = np.arange(-R, R + 1e-9, CELL)
grid = {}
for s, m in (("all", range(1, 13)), ("summer", SUMMER), ("winter", WINTER)):
    q = su[su.month.isin(m)]
    H, _, _ = np.histogram2d(q.y, q.x, bins=[edges, edges])
    grid[s] = dict(n=int(len(q)), H=H.astype(int).tolist())
bands = [("summit", 0, 3), ("upper", 3, 8), ("outer", 8, 1e9)]
bm = {k: su[(su.dist_from_summit_km >= a) & (su.dist_from_summit_km < b)].groupby("month").size().reindex(range(1, 13), fill_value=0).tolist()
      for k, a, b in bands}
dist = np.histogram(su.dist_from_summit_km.clip(upper=30), bins=np.arange(0, 31, 1))[0].tolist()
space = dict(R=R, cell=CELL, n=int(len(su)), grid=grid, bands=bm, dist=dist,
             years=su.groupby("year").size().reindex(years, fill_value=0).tolist())

# stations near the summit, for the map
st = json.load(open("dashboard/web/data.json"))["S"]
space["sta"] = [[s, round((o - SLON) * KX, 2), round((a - SLAT) * KY, 2)] for s, a, o in zip(st["sta"], st["lat"], st["lon"])
                if abs((o - SLON) * KX) < R and abs((a - SLAT) * KY) < R]

# --- basemap crop
Z, X0, Y0 = 11, 327, 718; WORLD = 256 * 2 ** Z
mx = lambda lon: (lon + 180) / 360 * WORLD - X0 * 256
my = lambda lat: (1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * WORLD - Y0 * 256
box = (mx(SLON - R / KX), my(SLAT + R / KY), mx(SLON + R / KX), my(SLAT - R / KY))
for nm in ("light", "dark"):
    Image.open(f"dashboard/web/basemap_{nm}.jpg").crop(tuple(round(x) for x in box)).resize((640, 640), Image.LANCZOS) \
        .save(f"{OUT}/basemap_{nm}.jpg", quality=72, optimize=True, progressive=True)

json.dump(dict(time=time, space=space), open(f"{OUT}/big_picture.json", "w"), separators=(",", ":"))
print("time", time["n"], time["per_class"], "| space su", space["n"], "| stations/yr", time["n_stations"])
print("bands", bm)
