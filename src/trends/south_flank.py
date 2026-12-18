"""Which flank su went missing after 2022? The counted RCS + LO2 su (drift_review.events) with a location
(extra_events cache: onset median, else centroid median), 2018-21 against 2022-25, per usable pair day:
  glacier:  the NPS 2021 glacier the location falls in, else the nearest within 1 km, else "off-ice" (locations are
            good to ~2.5-3 km, so neighbouring glaciers leak into each other; read it as a drainage, not a glacier),
  PNSN:     analyst su per calendar day 2-10 km from the summit by side, 2020-21 against 2022-25 (PNSN effort is
            roughly steady from 2020), an independent check that the south-flank loss is on the mountain,
  map:      su per usable day on a 1 km grid before and after, with the 2021 glacier outlines,
  examples: 6 + 6 random south-side (azimuth 90-270, 2-10 km) su before and after, RCS and LO2 trace + spectrogram.

  ~/miniconda3/envs/surface/bin/python src/trends/south_flank.py
Out: data/trends/south_flank.txt / .json; /data/wsd01/ak287/trends/south_flank/{map.png, fig/*.jpg, examples.csv}
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import shapefile
from pyproj import Transformer
from matplotlib.path import Path

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR
import drift_review
from drift_review import events
from decline_when import usable_days
from extra_events import SUMMIT, ERA

OUT = "/data/wsd01/ak287/trends/south_flank"
KX, KY = 111.32 * np.cos(np.radians(SUMMIT[0])), 110.57
SIDES = [("N", 315, 45), ("E", 45, 135), ("S", 135, 225), ("W", 225, 315)]


def glaciers():
    f = glob.glob(os.path.join(HERE, "..", "..", "data/glacier_outlines/nps2021/*.shp"))[0]
    r = shapefile.Reader(f)
    utm = Transformer.from_crs("EPSG:26910", "EPSG:4326", always_xy=True)
    G = []
    for sr in r.shapeRecords():
        p = np.asarray(sr.shape.points)
        lon, lat = utm.transform(p[:, 0], p[:, 1])
        xy = np.c_[(lon - SUMMIT[1]) * KX, (lat - SUMMIT[0]) * KY]
        parts = list(sr.shape.parts) + [len(xy)]
        for a, b in zip(parts[:-1], parts[1:]):
            G.append((sr.record["ShortName"], xy[a:b]))
    return G


def which(x, y, G):
    out = np.full(len(x), "off-ice", object)
    pts = np.c_[x, y]
    best = np.full(len(x), 1.0)              # nearest vertex within 1 km
    inside = np.zeros(len(x), bool)
    for name, ring in G:
        m = Path(ring).contains_points(pts)
        out[m & ~inside] = name; inside |= m
        d = np.min(np.hypot(pts[:, None, 0] - ring[None, ::4, 0], pts[:, None, 1] - ring[None, ::4, 1]), 1)
        k = ~inside & (d < best)
        out[k] = name; best[k] = d[k]
    return out


def side(az):
    return np.select([(az >= 315) | (az < 45), az < 135, az < 225], ["N", "E", "S"], "W")


def fig_one(r):
    drift_review.OUT = OUT
    return drift_review.fig(r)


def main():
    os.makedirs(os.path.join(OUT, "fig"), exist_ok=True)
    E, cut = events()
    days = usable_days()
    E = E[E.year.between(2018, 2025) & (E.label == "su")].copy()
    E["era2"] = np.where(E.year <= 2021, "2018-21", "2022-25")
    nd = {e: int(((days.year >= a) & (days.year <= b)).sum()) for e, (a, b) in ERA.items()}
    E = E.merge(pd.read_parquet("/data/wsd01/ak287/trends/pair_locs.parquet"), on="id", how="left").dropna(subset=["lat"])
    E["x"], E["y"] = (E.lon - SUMMIT[1]) * KX, (E.lat - SUMMIT[0]) * KY
    E["r"], E["az"] = np.hypot(E.x, E.y), np.degrees(np.arctan2(E.x, E.y)) % 360
    E["side"] = side(E.az)
    G = glaciers()
    F = E[E.r.between(2, 10)].copy()
    F["glacier"] = which(F.x.to_numpy(), F.y.to_numpy(), G)
    T = [f"located counted su 2018-25: {len(E)}; 2-10 km: {len(F)}; usable pair days " + ", ".join(f"{k} {v}" for k, v in nd.items())]
    out = {"n_days": nd}

    rate = lambda g, e: ((g.era2 == e).sum()) / nd[e]
    T.append("\n1. su 2-10 km per usable day by side, 2018-21 -> 2022-25")
    out["side"] = {}
    for s in ["N", "E", "S", "W"]:
        g = F[F.side == s]; a, b = rate(g, "2018-21"), rate(g, "2022-25")
        out["side"][s] = [round(a, 3), round(b, 3)]
        T.append(f"  {s}: {a:.3f} -> {b:.3f} (x{b / a:.2f})")

    T.append("\n2. su 2-10 km per usable day by glacier (in it or nearest within 1 km), largest losses first")
    rows = []
    for k, g in F.groupby("glacier"):
        a, b = rate(g, "2018-21"), rate(g, "2022-25")
        rows.append(dict(glacier=k, side=g.side.mode()[0], pre=round(a, 3), post=round(b, 3), lost=round(a - b, 3), n=len(g)))
    R = pd.DataFrame(rows).sort_values("lost", ascending=False)
    out["glacier"] = R.to_dict("records")
    tot = R.lost.sum()
    for r in R[R.n >= 30].itertuples():
        T.append(f"  {r.glacier:14s} {r.side}  {r.pre:.3f} -> {r.post:.3f}  lost {r.lost:+.3f}/day ({r.lost / tot:.0%} of the net loss)  n={r.n}")

    # 3. PNSN analyst su, 2-10 km by side, per calendar day
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "lat", "lon"])
    p = p[p.etype == "su"].drop_duplicates("evid")
    p["year"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.year
    px, py = (p.lon - SUMMIT[1]) * KX, (p.lat - SUMMIT[0]) * KY
    p["r"], p["side"] = np.hypot(px, py), side(np.degrees(np.arctan2(px, py)) % 360)
    p = p[p.r.between(2, 10)]
    cal = {"2020-21": 731, "2022-25": 1461}
    T.append("\n3. PNSN analyst su 2-10 km per calendar day by side, 2020-21 -> 2022-25 (our su per usable day, same years)")
    out["pnsn"] = {}
    d2 = {"2020-21": int(((days.year >= 2020) & (days.year <= 2021)).sum()), "2022-25": nd["2022-25"]}
    for s in ["N", "E", "S", "W"]:
        a = ((p.side == s) & p.year.between(2020, 2021)).sum() / cal["2020-21"]
        b = ((p.side == s) & p.year.between(2022, 2025)).sum() / cal["2022-25"]
        g = F[F.side == s]
        oa, ob = (g.year.between(2020, 2021)).sum() / d2["2020-21"], (g.year.between(2022, 2025)).sum() / d2["2022-25"]
        out["pnsn"][s] = dict(pnsn=[round(a, 4), round(b, 4)], ours=[round(oa, 3), round(ob, 3)])
        T.append(f"  {s}: PNSN {a:.3f} -> {b:.3f} (x{b / a:.2f}, n {int(a * 731)} -> {int(b * 1461)})   ours {oa:.3f} -> {ob:.3f} (x{ob / oa:.2f})")

    # 4. map
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    bins = np.arange(-11, 11.01, 1.0)
    H = {e: np.histogram2d(E.x[E.era2 == e], E.y[E.era2 == e], [bins, bins])[0].T / nd[e] for e in ERA}
    fg, ax = plt.subplots(1, 3, figsize=(15, 5.2), constrained_layout=True)
    vmax = max(h.max() for h in H.values())
    for a, (t, h, cm, vv) in zip(ax, [("su per usable day, 2018-21", H["2018-21"], "viridis", (0, vmax)),
                                       ("su per usable day, 2022-25", H["2022-25"], "viridis", (0, vmax)),
                                       ("change (2022-25 minus 2018-21)", H["2022-25"] - H["2018-21"], "RdBu", (-0.06, 0.06))]):
        m = a.pcolormesh(bins, bins, h, cmap=cm, vmin=vv[0], vmax=vv[1])
        for name, ring in G:
            a.plot(ring[:, 0], ring[:, 1], color="0.85" if cm == "viridis" else "0.4", lw=0.4)
        for rr in (2, 5, 10):
            a.add_patch(plt.Circle((0, 0), rr, fill=False, ls="--", lw=0.6, color="w" if cm == "viridis" else "k"))
        a.set_aspect("equal"); a.set_xlim(-11, 11); a.set_ylim(-11, 11); a.set_title(t, fontsize=10)
        a.set_xlabel("km east of summit"); fg.colorbar(m, ax=a, shrink=0.8)
    ax[0].set_ylabel("km north of summit")
    fg.savefig(os.path.join(OUT, "map.png"), dpi=110); plt.close(fg)

    # 5. examples, south side 2-10 km
    rng = np.random.default_rng(0)
    S = F[F.az.between(90, 270)]
    ex = []
    for e in ERA:
        g = S[S.era2 == e]
        g = g.iloc[rng.choice(len(g), 9, replace=False)].copy()
        g["code"] = [f"SF{e[:4]}_{i:02d}" for i in range(len(g))]
        ex.append(g)
    X = pd.concat(ex)
    X["day"] = X.day.astype(str)
    with Pool(6) as pool:
        ok = dict(pool.map(fig_one, X[["code", "day", "id"]].to_dict("records")))
    X["ok"] = X.code.map(ok)
    X = X[X.ok].groupby("era2").head(6)
    X[["code", "id", "day", "era2", "glacier", "r", "az", "la", "p_su"]].to_csv(os.path.join(OUT, "examples.csv"), index=False)
    out["examples"] = X[["code", "id", "day", "era2", "glacier"]].to_dict("records")
    T.append(f"\n4. map: {OUT}/map.png   5. examples: {len(X)} figures in {OUT}/fig (examples.csv)")
    open(os.path.join(TR, "south_flank.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "south_flank.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
