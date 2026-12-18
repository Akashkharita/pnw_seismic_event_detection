"""Locators of surfcat's ESEC location test (/home/ak287/surfcat/scripts), wrapped for catalog events. The grid
searches, outlier removal, association and bootstrap are surfcat's own functions (esec_locate.grid_locate / robust /
associate, esec_diag._locate_times logic), so a location here is the one surfcat would compute from the same inputs.

  pick_loc(cand)         first-arrival picks (a4 or analyst): esec_locate.locate, variant 3d_assoc, with the
                         200-resample station bootstrap
  time_loc(times)        one time per station (envelope onset, peak or centroid): esec_diag._locate_times
  median_loc(points)     coordinate-wise median of several methods' locations (esec_combine 'median'); the
                         recommended estimate is the median of the onset methods (surfcat docs/esec_loc2.html)
  gap_deg(...)           azimuthal gap seen from a location (esec_robust)

Frame: km east/north of the Rainier summit (the frame only places the grid; the grid itself is centred on the median
of the 4 earliest stations, as in surfcat). DEM tiles are read from a copy of surfcat's cache (DEM below).
"""
import os, sys
import numpy as np, pandas as pd

sys.path.insert(0, "/home/ak287/surfcat/scripts")
import esec_locate as L                                     # noqa: E402

DEM = "/data/wsd01/ak287/locate"                           # holds dem_tiles/ (copied from surfcat, extended as needed)
L.OUT = DEM                                                # esec_locate._tile reads/writes OUT/dem_tiles
SUMMIT = (46.85194, -121.76009)
AX = np.arange(-25, 25.01, 0.25)
BOOT = 200


def stations():
    """net, sta, lat, lon, elev_m for every station surfcat knows (ESEC table + its station_coords)."""
    a = pd.read_csv("/home/ak287/surfcat/data/esec_loc/stations.csv")
    b = pd.read_csv("/home/ak287/surfcat/data/qc/station_coords.csv")
    s = pd.concat([a, b[~b.set_index(["net", "sta"]).index.isin(a.set_index(["net", "sta"]).index)]], ignore_index=True)
    miss = s.elev_m.isna()
    if miss.any():
        s.loc[miss, "elev_m"] = L.elevation(s.lat[miss].values, s.lon[miss].values)
    return s[["net", "sta", "lat", "lon", "elev_m"]]


def to_ll(x, y):
    return SUMMIT[0] + y / 110.57, SUMMIT[1] + x / (111.32 * np.cos(np.radians(SUMMIT[0])))


def _frame(g):
    x, y = L.km_xy(g.lat.values, g.lon.values, *SUMMIT)
    return g.assign(x=x, y=y, z=g.elev_m.values / 1000)


def _grid(cx, cy):
    gx, gy = [a.ravel() for a in np.meshgrid(cx + AX, cy + AX)]
    la, lo = to_ll(gx, gy)
    return gx, gy, L.elevation(la, lo) / 1000


def gap_deg(x, y, sx, sy):
    az = np.sort(np.degrees(np.arctan2(np.asarray(sx) - x, np.asarray(sy) - y)) % 360)
    return float(np.max(np.diff(np.r_[az, az[0] + 360]))) if len(az) else np.nan


def pick_loc(cand, rng=None, boot=BOOT):
    """cand: candidate picks of one event (sta, lat, lon, elev_m, t (s), best (bool, highest-P pick per station)).
    Returns a dict or None (fewer than 4 consistent picks), as esec_locate.locate variant 3d_assoc."""
    if cand.sta.nunique() < L.MIN_STA:
        return None
    g = _frame(cand)
    first = g[g.best].sort_values("t").head(4)
    cx, cy = first.x.median(), first.y.median()
    g = g[np.hypot(g.x - cx, g.y - cy) <= L.MAX_DIST]
    if g.sta.nunique() < L.MIN_STA:
        return None
    G = _grid(cx, cy)
    b, st = L.associate(g, G, L.VELS)
    if len(st) < L.MIN_STA or np.abs(st.res).max() > L.MAX_RES:
        return None
    xy = boot_xy(st, G, rng or np.random.default_rng(0), boot)
    bs = np.hypot(xy[:, 0] - b["x"], xy[:, 1] - b["y"])
    la, lo = to_ll(b["x"], b["y"])
    return dict(lat=la, lon=lo, elev_km=b["z"], v_kms=b["v"], t0=b["t0"], misfit_s=b["misfit"], n_sta=len(st),
                n_sta_picked=int(cand.sta.nunique()), gap_deg=gap_deg(b["x"], b["y"], st.x, st.y),
                boot_med_km=float(np.median(bs)) if len(bs) else np.nan, boot_90_km=float(np.percentile(bs, 90)) if len(bs) else np.nan,
                on_edge=bool(abs(b["x"] - cx) >= 24.9 or abs(b["y"] - cy) >= 24.9), stations=" ".join(st.sta),
                x=b["x"], y=b["y"], boot_xy=xy)


def boot_xy(st, G, rng, boot=BOOT):
    """Station bootstrap of a grid-search location: (n, 2) km-frame x, y of the relocations of `boot` station
    resamples (with replacement; draws with fewer than MIN_STA distinct stations skipped) on every other node and
    velocity of the grid G. st: the stations the location kept (x, y, z, t)."""
    sub = tuple(a.reshape(len(AX), len(AX))[::2, ::2].ravel() for a in G)
    xy = []
    for _ in range(boot):
        k = rng.choice(len(st), len(st), replace=True)
        if len(np.unique(k)) < L.MIN_STA:
            continue
        q = L.grid_locate(st.x.values[k], st.y.values[k], st.z.values[k], st.t.values[k], *sub, L.VELS[::2])
        xy.append((q["x"], q["y"]))
    return np.array(xy).reshape(-1, 2)


def time_loc(times, rng=None, boot=0):
    """times: one row per station (sta, lat, lon, elev_m, t). As esec_diag._locate_times. boot > 0 adds the station
    bootstrap of pick_loc (boot_med_km, boot_90_km, boot_xy)."""
    g = times.dropna(subset=["t"]).drop_duplicates("sta")
    if len(g) < L.MIN_STA:
        return None
    g = _frame(g)
    first = g.sort_values("t").head(4)
    cx, cy = first.x.median(), first.y.median()
    g = g[np.hypot(g.x - cx, g.y - cy) <= L.MAX_DIST]
    if len(g) < L.MIN_STA:
        return None
    G = _grid(cx, cy)
    b, st = L.robust(g[["sta", "x", "y", "z", "t"]], G, L.VELS)
    if len(st) < L.MIN_STA or np.abs(st.res).max() > L.MAX_RES:
        return None
    la, lo = to_ll(b["x"], b["y"])
    out = dict(lat=la, lon=lo, elev_km=b["z"], v_kms=b["v"], t0=b["t0"], misfit_s=b["misfit"], n_sta=len(st),
               gap_deg=gap_deg(b["x"], b["y"], st.x, st.y), stations=" ".join(st.sta), x=b["x"], y=b["y"])
    if boot:
        xy = boot_xy(st, G, rng or np.random.default_rng(0), boot)
        bs = np.hypot(xy[:, 0] - b["x"], xy[:, 1] - b["y"])
        out.update(boot_xy=xy, boot_med_km=float(np.median(bs)) if len(bs) else np.nan,
                   boot_90_km=float(np.percentile(bs, 90)) if len(bs) else np.nan)
    return out


def median_loc(points):
    """Coordinate-wise median (km frame) of [(lat, lon)], NaNs skipped: (lat, lon, n, spread_km = median distance
    of the methods from it) or None."""
    p = [(a, b) for a, b in points if a is not None and np.isfinite(a) and np.isfinite(b)]
    if not p:
        return None
    x, y = L.km_xy(np.array([a for a, _ in p]), np.array([b for _, b in p]), *SUMMIT)
    mx, my = float(np.median(x)), float(np.median(y))
    la, lo = to_ll(mx, my)
    return la, lo, len(p), float(np.median(np.hypot(x - mx, y - my)))
