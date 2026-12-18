"""Magnitudes for catalog v3, with the calibration of magnitude.py (coefs.json, fitted on the v2 catalog) applied unchanged.

Per event-station: amp / snr_db from relabel_v3 days/<date>/qxn.csv (model v13 rows; the same peak Z 1-20 Hz velocity
gather_amps.py collects for v2), the station x quarter gain term of station_terms.csv re-pinned to LO2 (as magnitude.py),
hypocentral distance from, in this order: ComCat (earthquakes whose predicted arrival t0 + tt in validate/matches_comcat.csv
is within CC_TOL s of the v3 onset), the v3 location (locate_v3 onset_median, else a4), else the summit at the surface.
Event M = median over the NEAR_K nearest stations with SNR >= SNR_USE, as magnitude.py. Stations without a site term in
coefs.json (CC.MILD, CC.COPP, CC.LONR) are not used.

  ~/miniconda3/envs/surface/bin/python src/magnitude/magnitude_v3.py
Out: /data/wsd01/ak287/magnitude/magnitudes_v3.parquet (id, event_id, M, M_unc, n_mag, loc_basis, r_near_km, lat, lon)
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import magnitude as MG                                       # noqa: E402

RV3 = "/data/wsd01/ak287/relabel_v3/days"
LV3 = "/data/wsd01/ak287/locate_v3/days"
CC_TOL = 10.0


def one(d):
    f = os.path.join(d, "qxn.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 50:
        return None
    q = pd.read_csv(f, usecols=["id", "station", "model", "amp", "snr_db"])
    q = q[q.model == "v13"].drop(columns="model")
    ev = pd.read_csv(os.path.join(d, "events.csv"), usecols=["id", "event_id", "tref"])
    lf = os.path.join(LV3, os.path.basename(d), "locations.csv")
    if os.path.exists(lf) and os.path.getsize(lf) > 50:      # days with no events have a header-less file
        lo = pd.read_csv(lf).reindex(columns=["id", "onset_median_lat", "onset_median_lon", "a4_lat", "a4_lon"])  # a4 missing on some days
        lo["lat"] = lo.onset_median_lat.fillna(lo.a4_lat); lo["lon"] = lo.onset_median_lon.fillna(lo.a4_lon)
        ev = ev.merge(lo[["id", "lat", "lon"]], on="id", how="left")
    return q, ev


def main():
    days = sorted(glob.glob(os.path.join(RV3, "20*")))
    with Pool(16) as p:
        parts = [x for x in p.imap(one, days, chunksize=20) if x is not None]
    A = pd.concat([a for a, _ in parts], ignore_index=True)
    A = A[(A.amp > 0) & np.isfinite(A.amp)].copy()
    E = pd.concat([e for _, e in parts], ignore_index=True)
    for c in ["lat", "lon"]:
        E[c] = E.get(c, np.nan)
    E["t"] = pd.to_datetime(E.tref, utc=True, format="ISO8601")
    E["q"] = E.t.dt.tz_localize(None).dt.to_period("Q").astype(str)
    A["la"] = np.log10(A.amp.astype(float))
    A = A.merge(E[["id", "q"]], on="id")

    # gain terms re-pinned to LO2 (magnitude.load)
    c = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv")
    lo = c[c.station == "UW.LO2"].set_index("quarter").c
    qs = sorted(c.quarter.unique())
    lo = pd.Series(lo.reindex(qs).to_numpy()).interpolate(method="nearest").ffill().bfill().set_axis(qs)
    c["c"] = c.c - c.quarter.map(lo - lo.mean())
    A = A.merge(c.rename(columns={"quarter": "q"}), on=["station", "q"], how="left")
    A["c"] = A.c.fillna(A.station.map(c.groupby("station").c.median())).fillna(0.0)
    st = pd.read_csv(os.path.join(MG.REPO, "data", "trends", "stations.csv"))
    st["station"] = st.net + "." + st.sta
    sx, sy = MG.xy(st.lat, st.lon)
    A = A.merge(st.assign(sx=sx, sy=sy, sz=st.elev_m / 1000)[["station", "sx", "sy", "sz"]], on="station", how="left").dropna(subset=["sx"])

    # event locations: ComCat by predicted arrival, then v3 location, then summit
    cc = pd.read_csv("/data/wsd01/ak287/validate/matches_comcat.csv", low_memory=False, usecols=["id", "latitude", "longitude", "depth", "type", "t0", "tt"])
    cc = cc[cc.type == "earthquake"].drop_duplicates("id").dropna(subset=["t0", "tt"])
    cc["ta"] = pd.to_datetime(cc.t0, utc=True, format="ISO8601") + pd.to_timedelta(cc.tt, "s")
    m = pd.merge_asof(E.sort_values("t")[["id", "t"]], cc.sort_values("ta")[["ta", "latitude", "longitude", "depth"]],
                      left_on="t", right_on="ta", direction="nearest", tolerance=pd.Timedelta(CC_TOL, "s")).dropna(subset=["ta"])
    m = m.sort_values("t").drop_duplicates("ta")              # one ComCat event -> one v3 event (the nearest in time kept first)
    ex, ey = MG.xy(m.latitude, m.longitude)
    LOC = pd.DataFrame(dict(id=m.id, ex=ex, ey=ey, ez=-m.depth.clip(lower=0), loc_basis="ComCat"))
    o = E.dropna(subset=["lat"])
    ex, ey = MG.xy(o.lat, o.lon)
    LOC = pd.concat([LOC, pd.DataFrame(dict(id=o.id, ex=ex, ey=ey, ez=np.nan, loc_basis="catalog"))]).drop_duplicates("id")
    A = A.merge(LOC, on="id", how="left")
    A["loc_basis"] = A.loc_basis.fillna("summit assumed")
    A[["ex", "ey"]] = A[["ex", "ey"]].fillna(0.0)
    epi = np.hypot(A.ex - A.sx, A.ey - A.sy)
    A["R"] = np.maximum(np.hypot(epi, np.where(A.ez.notna(), A.sz - A.ez, MG.R_MIN)), MG.R_MIN)

    C = json.load(open(os.path.join(MG.W, "coefs.json")))
    M = MG.apply(A, C)
    out = E[["id", "event_id", "lat", "lon"]].merge(M, on="id", how="left")
    out.to_parquet(os.path.join(MG.W, "magnitudes_v3.parquet"), index=False)
    print(f"{len(out)} events; with M {out.M.notna().mean():.1%}; ComCat matched {len(m)}; loc basis",
          out.loc_basis.value_counts(normalize=True).round(3).to_dict())
    print("median M", round(out.M.median(), 2), "median M_unc", round(out.M_unc.median(), 2))


if __name__ == "__main__":
    main()
