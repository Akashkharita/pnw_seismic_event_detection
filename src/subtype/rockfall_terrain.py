"""Do heard su (rockfall candidates) come from steep, exposed, low-snow slopes? Infrasound fixes taken as the true
source location (the user's choice, 10 Dec 2026).

Terrain (spatial):
  locations  heard su: loud_infra fixes with >= 2 arrays, 90% region <= 10 km2, inside the grid (loud8/locs.csv);
             the same events at their catalog seismic location (for comparison); long su fixes (long70, good/broad);
             controls: CTRL random points per heard fix at the same distance from the summit, random azimuth, inside the
             10 m DEM (+-8 km) (distance-matched); and CTRL points with surface elevation within 50 m (elevation-matched)
  per point  slope at the point (10 m DEM, 50 m box smoothed); within a disk of R m: share of slope >= 35 deg and
             >= 45 deg, share on ice (NPS 2021 glacier + perennial snow outlines), share steep AND off ice
             ("exposed steep rock"); R = 500 m (main), 250 and 1000 m (robustness: fix uncertainty is ~1 km)
  test       heard vs control: medians, Mann-Whitney AUC; heard events outside the 16 km DEM are dropped
Snow (temporal), on the infrasound scan (direct/events.parquet, 28k su 2020-25, <= 10 km, M >= 0):
  heard = n_coh >= N_HEARD arrays (4 main, 8 robustness); Paradise SNOTEL snow depth on the event day (1,570 m)
  logistic: heard ~ snow-depth class + M + infra_noise_rel + sens + d_summit_km + ERA5 wind24_p (wind/noise and array
  sensitivity are the detection confounders: winter is windy and arrays under snow hear less)
  ~/miniconda3/envs/surface/bin/python src/subtype/rockfall_terrain.py [terrain] [snow]
Out: /data/wsd01/ak287/subtype/rockfall_terrain/{points.csv, snow.txt, terrain.png}
"""
import os, sys, glob, json
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter
from scipy.stats import mannwhitneyu
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
import loud_infra as LI                                        # noqa: E402

O = "/data/wsd01/ak287/subtype/rockfall_terrain"
SUB = "/data/wsd01/ak287/subtype/infra_scan"
ZK, CTRL, STEEP, VSTEEP = 8.0, 20, 35.0, 45.0
SUM, KX = LI.SUM, LI.KX
rng = np.random.default_rng(0)


def rasters():
    z = np.load(os.path.join(ROOT, "dashboard", "ref_gallery", "zoom", "dem10.npy")).astype(float); n = z.shape[0]; px = 2 * ZK * 1000 / n
    zs = uniform_filter(z, 5); gy, gx = np.gradient(zs, px); slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    c = (np.arange(n) + 0.5) * 2 * ZK / n - ZK                 # column -> x (km, east); row r -> y = -c[r] (north up)
    ice = np.zeros((n, n), bool)
    import shapefile
    from pyproj import Transformer
    utm = Transformer.from_crs("EPSG:26910", "EPSG:4326", always_xy=True)
    r = shapefile.Reader(glob.glob(os.path.join(ROOT, "data/glacier_outlines/nps2021/*.shp"))[0])
    for sr in r.shapeRecords():
        p = np.asarray(sr.shape.points); lon, lat = utm.transform(p[:, 0], p[:, 1])
        xy = np.c_[(lon - SUM[1]) * KX, (lat - SUM[0]) * 111.2]; parts = list(sr.shape.parts) + [len(xy)]
        for a, b in zip(parts[:-1], parts[1:]):
            ring = xy[a:b]
            if len(ring) < 3:
                continue
            ci = np.where((c >= ring[:, 0].min()) & (c <= ring[:, 0].max()))[0]; ri = np.where((-c >= ring[:, 1].min()) & (-c <= ring[:, 1].max()))[0]
            if not len(ci) or not len(ri):
                continue
            X, Y = np.meshgrid(c[ci], -c[ri]); m = Path(ring).contains_points(np.c_[X.ravel(), Y.ravel()]).reshape(X.shape)
            ice[np.ix_(ri, ci)] ^= m                           # even-odd: holes (nunataks) in a glacier ring flip back
    return z, slope, ice, c, px


def metrics(x, y, z, slope, ice, c, px, R):
    n = len(c); out = []
    rr = int(np.ceil(R / px)); dy, dx = np.mgrid[-rr:rr + 1, -rr:rr + 1]; disk = (dx ** 2 + dy ** 2) * px * px <= R * R
    for xi, yi in zip(x, y):
        if not (abs(xi) < ZK - R / 1000 and abs(yi) < ZK - R / 1000):
            out.append(dict(elev=np.nan, slope=np.nan, f35=np.nan, f45=np.nan, f_ice=np.nan, f_rock35=np.nan)); continue
        j, i = int(np.abs(c - xi).argmin()), int(np.abs(-c - yi).argmin())
        s = slope[i - rr:i + rr + 1, j - rr:j + rr + 1][disk]; g = ice[i - rr:i + rr + 1, j - rr:j + rr + 1][disk]
        out.append(dict(elev=z[i, j], slope=slope[i, j], f35=np.mean(s >= STEEP), f45=np.mean(s >= VSTEEP), f_ice=np.mean(g),
                        f_rock35=np.mean((s >= STEEP) & ~g)))
    return pd.DataFrame(out)


def xy(lat, lon):
    return (np.asarray(lon) - SUM[1]) * KX, (np.asarray(lat) - SUM[0]) * 111.2


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    u, p = mannwhitneyu(a, b); return u / (len(a) * len(b)), p


def terrain():
    z, slope, ice, c, px = rasters()
    print(f"DEM {len(c)}^2 px of {px:.0f} m; ice share of the 16 km box {ice.mean():.2f}; slope >= 35 deg share {np.mean(slope >= 35):.2f}")
    L = pd.read_csv(f"{SUB}/loud8/locs.csv"); L = L[(L.ok == True) & (L.n_baz >= 2) & (L.area_km2 <= 10)
                                                    & L.lat.between(46.742, 46.968) & L.lon.between(-121.928, -121.592)]
    E = pd.read_csv(f"{SUB}/loud8/events.csv").set_index("id")
    G = pd.read_csv(f"{SUB}/long70/locs.csv"); G = G[G.ok == True]
    hx, hy = xy(L.lat, L.lon); sx, sy = xy(E.loc[L.id, "lat"], E.loc[L.id, "lon"]); gx, gy = xy(G.lat, G.lon)
    # controls
    r = np.hypot(hx, hy); th = rng.uniform(0, 2 * np.pi, (len(r), CTRL)); cx = (r[:, None] * np.sin(th)).ravel(); cy = (r[:, None] * np.cos(th)).ravel()
    zz = z.ravel(); YY, XX = np.meshgrid(-c, c, indexing="ij"); ok = (np.abs(XX) < ZK - 1.1) & (np.abs(YY) < ZK - 1.1)
    ex, ey = [], []
    for zi in metrics(hx, hy, z, slope, ice, c, px, 500).elev:
        k = np.where(ok.ravel() & (np.abs(zz - zi) < 50))[0]
        if np.isfinite(zi) and len(k):
            pick = rng.choice(k, CTRL); ex += list(XX.ravel()[pick]); ey += list(YY.ravel()[pick])
    rows = []
    for R in (500, 250, 1000):
        for name, X, Y in [("heard (infra fix)", hx, hy), ("heard (seismic loc)", sx, sy), ("long su (infra fix)", gx, gy),
                           ("control: same distance", cx, cy), ("control: same elevation", np.array(ex), np.array(ey))]:
            m = metrics(X, Y, z, slope, ice, c, px, R); m["set"] = name; m["R"] = R; m["x"] = X; m["y"] = Y; rows.append(m)
    P = pd.concat(rows, ignore_index=True); os.makedirs(O, exist_ok=True); P.to_csv(f"{O}/points.csv", index=False)
    cols = ["elev", "slope", "f35", "f45", "f_ice", "f_rock35"]
    for R in (500, 250, 1000):
        Q = P[P.R == R]; print(f"\n== disk R = {R} m (medians; n with terrain)")
        print(Q.groupby("set")[cols].median().round(2).assign(n=Q.dropna(subset=["slope"]).groupby("set").size()).to_string())
        h = Q[Q.set == "heard (infra fix)"]
        for ctl in ["control: same distance", "control: same elevation", "heard (seismic loc)"]:
            q = Q[Q.set == ctl]
            print(f"  heard vs {ctl}: " + ", ".join(f"{k} AUC {auc(h[k], q[k])[0]:.2f} (p {auc(h[k], q[k])[1]:.0e})" for k in ["slope", "f35", "f_ice", "f_rock35"]))
    plot(P, z, slope, ice, c)


def plot(P, z, slope, ice, c):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 5.4))
    ext = [c[0], c[-1], -c[-1], -c[0]]
    rgb = np.dstack([np.clip(slope / 60, 0, 1)] * 3); rgb[ice] = rgb[ice] * 0.4 + np.array([0.55, 0.75, 1.0]) * 0.6
    ax[0].imshow(rgb, extent=ext, origin="upper")
    Q = P[P.R == 500]
    for s, col, mk in [("heard (infra fix)", "#dc2626", "o"), ("long su (infra fix)", "#16a34a", "s")]:
        q = Q[Q.set == s]; ax[0].scatter(q.x, q.y, s=14, c=col, marker=mk, edgecolor="k", lw=.3, label=s)
    ax[0].set(xlim=(-8, 8), ylim=(-8, 8), xlabel="km east of summit", ylabel="km north", title="Slope (white = steep) and ice (blue), NPS 2021")
    ax[0].legend(loc="lower left", fontsize=8)
    C = {"heard (infra fix)": "#dc2626", "heard (seismic loc)": "#f59e0b", "control: same distance": "#6b7280", "control: same elevation": "#111827"}
    for k, a, t in [("f_rock35", ax[1], "share of 500 m disk that is steep (>= 35 deg) AND ice-free"), ("f_ice", ax[2], "share of 500 m disk on glacier / perennial snow")]:
        for s, col in C.items():
            v = np.sort(Q[Q.set == s][k].dropna()); a.plot(v, np.linspace(0, 1, len(v)), c=col, lw=2, label=s)
        a.set(xlabel=t, ylabel="cumulative share of points"); a.legend(fontsize=8, loc="lower right")
    fig.tight_layout(); fig.savefig(f"{O}/terrain.png", dpi=120)


def snow():
    import statsmodels.formula.api as smf
    sys.path.insert(0, os.path.join(HERE, "..", "trends")); from climate import snotel
    w = snotel()
    S = pd.read_parquet(f"{SUB}/direct/events.parquet")
    W24 = pd.read_parquet("/data/wsd01/ak287/source/epoch/catalog_columns.parquet", columns=["id", "wind24_p"])
    S = S.merge(W24, on="id", how="left"); S["day"] = pd.to_datetime(S.t_onset).dt.tz_localize(None).dt.normalize()
    S["depth"] = S.day.map(w.depth); S = S.dropna(subset=["depth", "infra_noise_rel", "wind24_p"])
    S["snow"] = pd.cut(S.depth, [-1, 5, 100, 250, 1e4], labels=["0-5 cm", "5-100", "100-250", ">250"])
    out = []
    for nh in (4, 8):
        S["heard"] = (S.n_coh >= nh).astype(int)
        t = S.groupby("snow", observed=True).agg(n=("heard", "size"), heard=("heard", "sum")); t["pct"] = (100 * t.heard / t.n).round(2)
        out.append(f"\n== heard = n_coh >= {nh}: raw share by Paradise snow depth\n{t.to_string()}")
        f = smf.logit("heard ~ C(snow, Treatment('0-5 cm')) + M + infra_noise_rel + sens + d_summit_km + wind24_p", S).fit(disp=0)
        or_ = np.exp(f.params).round(2); ci = np.exp(f.conf_int()).round(2)
        out.append("adjusted odds ratios (vs 0-5 cm), M, noise, sensitivity, distance, wind:\n"
                   + pd.DataFrame({"OR": or_, "lo": ci[0], "hi": ci[1], "p": f.pvalues.round(4)}).to_string())
        su = S[S.day.dt.month.isin([6, 7, 8, 9, 10, 11])]
        f2 = smf.logit("heard ~ I(depth > 5) + M + infra_noise_rel + sens + d_summit_km + wind24_p", su).fit(disp=0)
        out.append(f"Jun-Nov only (snow vs none within the same months): OR {np.exp(f2.params.iloc[1]):.2f} "
                   f"[{np.exp(f2.conf_int().iloc[1, 0]):.2f}-{np.exp(f2.conf_int().iloc[1, 1]):.2f}] p {f2.pvalues.iloc[1]:.3f}, n {len(su)}, heard {su.heard.sum()}")
    txt = "\n".join(out); print(txt); open(f"{O}/snow.txt", "w").write(txt)


if __name__ == "__main__":
    for k in (sys.argv[1:] or ["terrain", "snow"]):
        dict(terrain=terrain, snow=snow)[k]()
    print("ROCKFALL_TERRAIN_DONE")
