"""Station history of the detection network, 2010-2025: which station ran on which day, for how many hours, and whether
station QC (data/station_qc/bad_spans.csv) kept it. First step of separating a real change in the event rate from the
growth of the network.

Per station-day, from the GPU detection run (data/detection_gpu): status of run_log.csv (ok / fetch_error /
insufficient), detections, hours of data (rows of <sta>_<day>_probs.npz x 10 s window step; gaps inside a day are not
in the file, so this is the data actually classified) and bad = inside a QC bad span. usable = ok, >= MIN_H hours and
not bad.

  ~/miniconda3/envs/surface/bin/python src/trends/station_history.py
Out: data/trends/station_days.csv (net, sta, day, status, n_det, hours, bad, usable)
     data/trends/stations.csv     (per station: lat, lon, elev_m, d_summit_km, first / last usable day, usable share
                                   per year y2010 .. y2025)
     data/trends/station_history.txt (stations per year; the core stations usable in every year)
"""
import os, sys, glob
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(REPO, "src", "retrain")); sys.path.insert(0, os.path.join(REPO, "src", "locate"))
DET = os.path.join(REPO, "data", "detection_gpu")
OUT = os.path.join(REPO, "data", "trends")
BAD = os.path.join(REPO, "data", "station_qc", "bad_spans.csv")
STEP_S = 10                                       # detector window step: one probs.npz row per 10 s
MIN_H = 12                                        # hours of data for a usable station-day
CORE_SHARE = 0.7                                  # core station: usable on >= 70% of the days of every year
YEARS = range(2010, 2026)


def hours(f):
    try:
        with np.load(f) as z:
            return z["p0"].shape[0] * STEP_S / 3600
    except Exception:
        return np.nan


def coords():
    import locators as LC
    from pick_summit import STATIONS, km
    s = LC.stations()
    for ns, (la, lo, el) in STATIONS.items():
        n, st = ns.split(".")
        if not ((s.net == n) & (s.sta == st)).any():
            s = pd.concat([s, pd.DataFrame([dict(net=n, sta=st, lat=la, lon=lo, elev_m=el)])], ignore_index=True)
    s = s.drop_duplicates(["net", "sta"])
    return s.assign(d_summit_km=km(s.lat.values, s.lon.values).round(1))


def main():
    os.makedirs(OUT, exist_ok=True)
    r = pd.read_csv(os.path.join(DET, "run_log.csv"))
    r["day"] = pd.to_datetime(r.tag.str[:8], format="%Y%m%d")
    r = r[r.day.dt.year.isin(YEARS)].drop_duplicates(["net", "sta", "day"], keep="last")
    f = [os.path.join(DET, str(d.year), f"{n}.{s}_{t}_probs.npz") for n, s, d, t in zip(r.net, r.sta, r.day, r.tag)]
    with Pool(16) as p:
        r["hours"] = p.map(hours, f, chunksize=200)
    r.loc[r.status != "ok", "hours"] = 0.0
    r["ns"] = r.net + "." + r.sta
    r["bad"] = False
    for b in pd.read_csv(BAD).itertuples():
        r.loc[(r.ns == b.station) & (r.day >= b.start) & (r.day < b.end), "bad"] = True
    r["usable"] = (r.status == "ok") & (r.hours >= MIN_H) & ~r.bad
    d = r[["net", "sta", "day", "status", "n", "hours", "bad", "usable"]].rename(columns={"n": "n_det"})
    d.to_csv(os.path.join(OUT, "station_days.csv"), index=False)

    # per station and year: share of the year's days usable (days the run did not try count as not usable)
    ndays = {y: 366 if y % 4 == 0 else 365 for y in YEARS}
    u = d[d.usable].assign(year=d.day.dt.year).groupby(["net", "sta", "year"]).size().unstack(fill_value=0)
    u = u.reindex(columns=list(YEARS), fill_value=0)
    share = (u / pd.Series(ndays)).round(3)
    share.columns = [f"y{y}" for y in share.columns]
    span = d[d.usable].groupby(["net", "sta"]).day.agg(first="min", last="max")
    S = coords().merge(span.reset_index(), on=["net", "sta"], how="right").merge(share.reset_index(), on=["net", "sta"], how="left")
    S = S.sort_values("d_summit_km")
    S.to_csv(os.path.join(OUT, "stations.csv"), index=False)

    yc = [f"y{y}" for y in YEARS]
    core = S[(S[yc] >= CORE_SHARE).all(axis=1)]
    per_year = (S[yc] >= 0.5).sum().rename("stations usable >= 50% of the year")
    run = d[d.status == "ok"].assign(year=d.day.dt.year).groupby("year").apply(lambda g: g.groupby("day").size().mean()).round(1)
    L = ["Detection network history (data/detection_gpu run_log + probs.npz hours, station QC bad spans)",
         f"usable station-day: status ok, >= {MIN_H} h of data, not in a QC bad span\n",
         "stations per year:", pd.concat([per_year.set_axis(list(YEARS)), run.rename("mean stations running per day")], axis=1).to_string(),
         f"\ncore stations (usable on >= {CORE_SHARE:.0%} of the days of every year {YEARS[0]}-{YEARS[-1]}): {len(core)}",
         core[["net", "sta", "d_summit_km", "first", "last"] + yc].to_string(index=False),
         "\nevery station (usable share per year):", S[["net", "sta", "d_summit_km", "first", "last"] + yc].to_string(index=False)]
    open(os.path.join(OUT, "station_history.txt"), "w").write("\n".join(L))
    print("\n".join(L))


if __name__ == "__main__":
    main()
