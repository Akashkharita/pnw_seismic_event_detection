"""How much of ENVELOC's error is the grid? Measured on the real reference events, not random points.

For each PNSN-located surface event with an ENVELOC location (uncert/ref_errors.csv, method enveloc, su), rebuild the
grid enveloc built for it: XCOR's default grid over the stations of that event (days/<date>/xcor.csv 'stations'),
20 latitudes x 25 longitudes from min - 0.33 span to max + 0.33 span (enveloc core.py). Then:
  snap_km     distance from the PNSN location to the nearest node: the error a perfect locator on this grid still has
  node_dx/dy  node spacing, km
  on_node     check that the ENVELOC answer is a node of the rebuilt grid (confirms the rebuild)
and the share of the total error the grid can explain.

  ~/miniconda3/envs/surface/bin/python src/locate/grid_snap.py
Out: data/locate/grid_snap.csv, data/locate/grid_snap.txt
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from pick_summit import STATIONS                     # noqa: E402

U = "/data/wsd01/ak287/locate/uncert"
DAYS = "/data/wsd01/ak287/locate/days"
OUT = os.path.join(HERE, "..", "..", "data", "locate")
COORD = {k.split(".")[1]: v for k, v in STATIONS.items()}


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lat1 - lat2) * 110.57, (lon1 - lon2) * 111.32 * np.cos(np.radians((lat1 + lat2) / 2)))


def main():
    E = pd.read_csv(os.path.join(U, "ref_errors.csv"))
    E = E[(E.method == "enveloc") & (E.cls == "su")]
    R = pd.read_csv(os.path.join(U, "ref_pnsn.csv"))[["evid", "lat", "lon", "t0"]]
    E = E.merge(R, on="evid")
    E["day"] = pd.to_datetime(E.t0, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    X = []
    for d in sorted(E.day.unique()):
        for dd in {d, (pd.Timestamp(d) - pd.Timedelta(days=1)).strftime("%Y-%m-%d"), (pd.Timestamp(d) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")}:
            f = os.path.join(DAYS, dd, "xcor.csv")
            if os.path.exists(f):
                X.append(pd.read_csv(f))
    X = pd.concat([x for x in X if len(x)]).drop_duplicates("id").rename(columns={"lat": "e_lat", "lon": "e_lon"})
    E = E.merge(X[["id", "e_lat", "e_lon", "stations"]], on="id")
    rows = []
    for r in E.itertuples():
        c = np.array([COORD[s][:2] for s in r.stations.split() if s in COORD])
        la, lo = c[:, 0], c[:, 1]
        lats = np.linspace(la.min() - 0.33 * np.ptp(la), la.max() + 0.33 * np.ptp(la), 20)
        lons = np.linspace(lo.min() - 0.33 * np.ptp(lo), lo.max() + 0.33 * np.ptp(lo), 25)
        LA, LO = np.meshgrid(lats, lons, indexing="ij")
        snap = km(r.lat, r.lon, LA, LO).min()
        on_node = km(r.e_lat, r.e_lon, LA, LO).min() < 0.01
        inside = lats[0] <= r.lat <= lats[-1] and lons[0] <= r.lon <= lons[-1]
        rows.append(dict(id=r.id, evid=r.evid, err_km=r.err_km, snap_km=snap, n_grid_sta=len(c),
                         node_dy_km=(lats[1] - lats[0]) * 110.57,
                         node_dx_km=(lons[1] - lons[0]) * 111.32 * np.cos(np.radians(lats.mean())),
                         on_node=on_node, truth_inside=inside))
    G = pd.DataFrame(rows)
    os.makedirs(OUT, exist_ok=True)
    G.to_csv(os.path.join(OUT, "grid_snap.csv"), index=False)
    q = lambda s: f"median {s.median():.2f}, mean {s.mean():.2f}, 90% {s.quantile(.9):.2f}"
    sp = np.hypot(G.node_dx_km, G.node_dy_km) / np.sqrt(2)
    other = np.sqrt(np.clip(G.err_km.median() ** 2 - G.snap_km.median() ** 2, 0, None))
    by = G.groupby(pd.cut(G.n_grid_sta, [0, 4, 6, 9, 30]), observed=True).agg(
        n=("id", "size"), spacing_km=("node_dx_km", "median"), snap_km=("snap_km", "median"), err_km=("err_km", "median")).round(2)
    L = [f"PNSN-located surface events with an ENVELOC location: {len(G)} (rebuilt grid matches ENVELOC's answer for {G.on_node.mean():.0%})",
         f"node spacing east-west (km): {q(G.node_dx_km)}",
         f"node spacing north-south (km): {q(G.node_dy_km)}",
         f"grid (snap) error, PNSN location to nearest node (km): {q(G.snap_km)}",
         f"ENVELOC total error (km): {q(G.err_km)}",
         f"PNSN location inside the event's grid: {G.truth_inside.mean():.0%}",
         f"median snap vs 0.38 x median spacing: {G.snap_km.median():.2f} vs {0.3826 * sp.median():.2f} km (random-point theory)",
         f"other errors, sqrt(total_median^2 - snap_median^2): {other:.2f} km",
         "\nby number of stations in the grid", by.to_string()]
    s = "\n".join(L) + "\n"
    open(os.path.join(OUT, "grid_snap.txt"), "w").write(s)
    print(s)


if __name__ == "__main__":
    main()
