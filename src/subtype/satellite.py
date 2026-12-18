"""Satellite check of surface-event types: Sentinel-2 before/after images (ledger C74 next step).

Controls: known Rainier rockfalls, ice falls, avalanches and debris flows since Sentinel-2 (mid 2015) with an ESEC
location (the flow-log entries only carry the summit). If fresh deposits of known events are not visible, catalog events
cannot be checked this way. Candidates: catalog events the model calls rockfall, snow avalanche or debris flow
(data/subtype/cands_pred.csv), most confident first; their locations are uncertain by ~7 km (median u90), so the image
covers the whole upper mountain and marks the catalog location and its u90 circle.

Images: Sentinel-2 L2A from the Earth Search STAC (AWS open data, no login). For each event, the clearest scene in the
WINDOW_D days before and after: cloud and shadow share of the box from the scene classification (SCL 3, 8, 9, 10) below
MAX_CLOUD, nearest in time first. True colour from the red, green and blue reflectance (10 m) before and after side by side, plus a change score: pixels
within R_NEAR km of the location whose mean visible reflectance was above BRIGHT_R (snow or ice) and fell by more than
DROP_R (fresh rock or dirt on snow), as a share,
against the same share in the rest of the box (a whole-scene melt or new snow changes both alike).

  ~/miniconda3/envs/surface/bin/python src/subtype/satellite.py [--n_cand 25]
Out: data/subtype/satellite/<id>.png, data/subtype/satellite.csv
"""
import os, sys, argparse, json
from concurrent.futures import ThreadPoolExecutor
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F

STAC = "https://earth-search.aws.element84.com/v1"
OUTD = os.path.join(F.REPO, "data", "subtype", "satellite")
WINDOW_D, MAX_CLOUD = 60, 0.10
BOX_CONTROL_KM, BOX_CAND_KM = 5.0, 14.0
R_NEAR = 1.5
BRIGHT_R, DARK_R, DROP_R = 0.5, 0.3, 0.15                     # bright = snow or ice; drop = fresh rock or dirt on it


def stretch(r):
    """Display: one stretch for both images of a pair would hide snow texture, so each is stretched from its own 1st to
    99.7th percentile with a mild gamma; snow keeps its texture."""
    v = r[np.isfinite(r)]
    lo, hi = (np.percentile(v, [1, 99.7]) if v.size else (0, 1))
    x = np.clip((np.nan_to_num(r, nan=0) - lo) / max(hi - lo, 1e-6), 0, 1) ** 0.8
    return (x * 255).astype(np.uint8)
S2_START = pd.Timestamp("2015-07-01", tz="UTC")
SUMMIT = F.VOLC["Rainier"]


def targets(n_cand):
    R = pd.read_csv(os.path.join(F.W, "refs.csv"))
    R["t0"] = pd.to_datetime(R.t0, utc=True, format="ISO8601")
    c = R[(R.volcano == "Rainier") & R.cls.isin(F.MASS) & (R.source == "ESEC") & (R.t0 >= S2_START)]
    T = [dict(id=r.id, kind="control", cls=r.cls, p=1.0, t0=r.t0, lat=r.lat, lon=r.lon, u90=0.5, box=BOX_CONTROL_KM, note=r.note)
         for r in c.itertuples()]
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "u90_km"])
    P = pd.read_csv(os.path.join(F.REPO, "data", "subtype", "cands_pred.csv")).merge(C, on="id")
    P["t0"] = pd.to_datetime(P.t0, utc=True, format="ISO8601")
    P = P[P.pred.isin(["rockfall", "snow avalanche", "debris flow"]) & (P.t0 >= S2_START)].sort_values("p_pred", ascending=False).head(n_cand)
    T += [dict(id=r.id, kind="candidate", cls=r.pred, p=r.p_pred, t0=r.t0, lat=r.lat, lon=r.lon, u90=r.u90_km if np.isfinite(r.u90_km) else 5.0,
               box=BOX_CAND_KM, note=f"M {r.M:.2f}") for r in P.itertuples()]
    return T


def box_ll(lat, lon, km):
    dlat, dlon = km / 2 / 110.57, km / 2 / (111.32 * np.cos(np.radians(lat)))
    return lon - dlon, lat - dlat, lon + dlon, lat + dlat


def read_window(href, bounds_ll, out_shape=None):
    import rasterio
    from rasterio.warp import transform_bounds
    from rasterio.windows import from_bounds
    from rasterio.enums import Resampling
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif", GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="2"):
        with rasterio.open(href) as ds:
            b = transform_bounds("EPSG:4326", ds.crs, *bounds_ll)
            w = from_bounds(*b, ds.transform)
            kw = dict(window=w, boundless=True, fill_value=0)
            if out_shape is not None:
                kw.update(out_shape=(ds.count,) + out_shape, resampling=Resampling.nearest)
            return ds.read(**kw)


def scenes(t, cen_ll, bounds_ll):
    from pystac_client import Client
    cl = Client.open(STAC)
    a, b = (t - pd.Timedelta(days=WINDOW_D)).strftime("%Y-%m-%d"), (t + pd.Timedelta(days=WINDOW_D)).strftime("%Y-%m-%d")
    it = cl.search(collections=["sentinel-2-l2a"], intersects={"type": "Point", "coordinates": list(cen_ll)}, datetime=f"{a}/{b}",
                   query={"eo:cloud_cover": {"lt": 80}}, max_items=200).item_collection()
    out, seen = [], set()
    for i in it:
        d = i.datetime
        key = d.strftime("%Y-%m-%d")
        if key in seen or "scl" not in i.assets or "visual" not in i.assets:
            continue
        seen.add(key)
        sc = {}
        for b in ["red", "green", "blue"]:
            rb = (i.assets[b].extra_fields.get("raster:bands") or [{}])[0]
            sc[b] = (rb.get("scale", 1e-4), rb.get("offset", 0.0))
        out.append(dict(t=pd.Timestamp(d), scl=i.assets["scl"].href, visual=i.assets["visual"].href, tile=i.properties.get("s2:mgrs_tile", ""),
                        bands={b: i.assets[b].href for b in ["red", "green", "blue"]}, scale=sc))
    return out


def cloud_share(s, bounds_ll):
    try:
        z = read_window(s["scl"], bounds_ll)[0]
    except Exception as ex:
        return np.nan
    if (z == 0).mean() > 0.2:
        return np.nan                                     # outside the tile's data
    return float(np.isin(z, [3, 8, 9, 10]).mean())


def one(tg):
    t = tg["t0"]
    if tg["kind"] == "control":
        cen = (tg["lon"], tg["lat"])
    else:
        cen = (SUMMIT[1], SUMMIT[0])
    bounds = box_ll(cen[1], cen[0], tg["box"])
    S = scenes(t, cen, bounds)
    before = sorted([s for s in S if s["t"] < t], key=lambda s: t - s["t"])
    after = sorted([s for s in S if s["t"] > t], key=lambda s: s["t"] - t)
    pick = {}
    for nm, L in [("before", before), ("after", after)]:
        for s in L:
            c = cloud_share(s, bounds)
            if np.isfinite(c) and c < MAX_CLOUD:
                pick[nm] = dict(s, cloud=c)
                break
    res = dict(id=tg["id"], kind=tg["kind"], cls=tg["cls"], p=tg["p"], t0=str(t), lat=tg["lat"], lon=tg["lon"], u90_km=tg["u90"],
               note=tg["note"], n_scenes=len(S))
    if len(pick) < 2:
        res["status"] = "no clear pair"
        res.update({f"{k}_date": str(v["t"].date()) for k, v in pick.items()})
        return res
    px = int(round(tg["box"] * 100))                        # 10 m pixels
    refl = {}
    for k, v in pick.items():                               # surface reflectance, red/green/blue at 10 m
        bands = []
        for b in ["red", "green", "blue"]:
            dn = read_window(v["bands"][b], bounds, (px, px))[0].astype(float)
            sc, off = v["scale"][b]
            bands.append(np.where(dn > 0, dn * sc + off, np.nan))
        refl[k] = np.stack(bands, 2)
    valid = np.isfinite(refl["before"]).all(2) & np.isfinite(refl["after"]).all(2)
    for k, v in pick.items():                               # cloud, thin cirrus and shadow pixels out
        valid &= ~np.isin(read_window(v["scl"], bounds, (px, px))[0], [3, 8, 9, 10])
    g = {k: np.nanmean(v, 2) for k, v in refl.items()}
    dark = (g["before"] > BRIGHT_R) & (g["before"] - g["after"] > DROP_R) & valid
    light = (g["before"] < DARK_R) & (g["after"] - g["before"] > DROP_R) & valid   # fresh ice or snow debris on rock
    img = {k: stretch(v) for k, v in refl.items()}
    yy, xx = np.mgrid[0:px, 0:px]
    ex = (tg["lon"] - bounds[0]) / (bounds[2] - bounds[0]) * px
    ey = (bounds[3] - tg["lat"]) / (bounds[3] - bounds[1]) * px
    r_near = R_NEAR if tg["kind"] == "control" else max(R_NEAR, min(tg["u90"], 6.0))
    near = (np.hypot(xx - ex, yy - ey) <= r_near * 100) & valid
    far = ~near & valid
    res.update(status="ok", before_date=str(pick["before"]["t"].date()), after_date=str(pick["after"]["t"].date()),
               gap_days=(pick["after"]["t"] - pick["before"]["t"]).days, cloud_before=round(pick["before"]["cloud"], 3),
               cloud_after=round(pick["after"]["cloud"], 3), tile=pick["before"]["tile"],
               dark_near_pct=round(100 * dark[near].mean(), 2) if near.any() else np.nan,
               dark_far_pct=round(100 * dark[far].mean(), 2) if far.any() else np.nan,
               light_near_pct=round(100 * light[near].mean(), 2) if near.any() else np.nan,
               light_far_pct=round(100 * light[far].mean(), 2) if far.any() else np.nan,
               masked_pct=round(100 * (1 - valid.mean()), 1),
               bright_before_near_pct=round(100 * (g["before"][near] > BRIGHT_R).mean(), 1) if near.any() else np.nan)
    save_png(tg, img, res, ex, ey, r_near * 100, dark, light, valid)
    return res


def save_png(tg, img, res, ex, ey, rpx, dark, light, valid):
    from PIL import Image, ImageDraw
    h, w, _ = img["before"].shape
    gap = 12
    canvas = Image.new("RGB", (3 * w + 2 * gap, h + 30), (255, 255, 255))
    ov = (img["after"].astype(float) * 0.55).astype(np.uint8)
    ov[~valid] = [90, 90, 90]                               # cloud or shadow in either image
    ov[dark] = [255, 0, 255]                                # bright-to-dark pixels in magenta
    ov[light] = [0, 230, 255]                               # dark-to-bright pixels in cyan
    for k, (im, lab) in enumerate([(img["before"], f"before {res['before_date']}"), (img["after"], f"after {res['after_date']}"),
                                   (ov, "change: darker magenta, brighter cyan, cloud grey")]):
        p = Image.fromarray(im)
        d = ImageDraw.Draw(p)
        d.ellipse([ex - rpx, ey - rpx, ex + rpx, ey + rpx], outline=(255, 210, 0), width=2)
        d.line([ex - 8, ey, ex + 8, ey], fill=(255, 210, 0), width=2); d.line([ex, ey - 8, ex, ey + 8], fill=(255, 210, 0), width=2)
        canvas.paste(p, (k * (w + gap), 30))
        ImageDraw.Draw(canvas).text((k * (w + gap) + 4, 8), lab, fill=(0, 0, 0))
    os.makedirs(OUTD, exist_ok=True)
    canvas.save(os.path.join(OUTD, f"{tg['id']}.png"), optimize=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_cand", type=int, default=25)
    a = ap.parse_args()
    T = targets(a.n_cand)
    print(len(T), "targets:", pd.Series([t["kind"] for t in T]).value_counts().to_dict(), flush=True)
    rows = []
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(lambda t: _safe(t), T):
            rows.append(r)
            print(r["id"], r["kind"], r["cls"], r.get("status"), r.get("before_date"), r.get("after_date"), r.get("dark_near_pct"), r.get("dark_far_pct"), flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(os.path.join(F.REPO, "data", "subtype", "satellite.csv"), index=False)
    print(D.groupby(["kind", "status"]).size())


def _safe(t):
    try:
        return one(t)
    except Exception as ex:
        return dict(id=t["id"], kind=t["kind"], cls=t["cls"], status="error " + repr(ex)[:150])


if __name__ == "__main__":
    main()
