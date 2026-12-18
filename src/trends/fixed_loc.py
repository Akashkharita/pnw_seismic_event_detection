"""Locations from the 2010 station set only, for the sector (glacier-group) counts of the trend work.

A location from the full network moves as stations are added (more stations on one flank pull it there), which could
fake a spatial trend. Here every old-network-rule event (old_labels.py) is relocated with the stations that ran in
2010-2013 only (usable on > 50% of days): UW.STAR, RCM, RCS, RER, FMW, LON, LO2, RVC and CC.OBSR, PANH. Two
methods of src/locate (same picks / envelope onsets as locate.py, bad spans dropped): a4 (first-arrival picks,
locators.pick_loc) and env_onset (envelope onsets, locators.time_loc); fixed = their coordinate-wise median.

    ~/miniconda3/envs/surface/bin/python src/trends/fixed_loc.py --procs 10
Out: /data/wsd01/ak287/trends/fixed_loc/<day>.csv (id, a4_lat/lon/n_sta, env_lat/lon/n_sta, lat, lon), all.csv
"""
import os, sys, glob, time, argparse
os.environ.setdefault("OMP_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "locate")); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
LOC = "/data/wsd01/ak287/locate/days"
OUT = "/data/wsd01/ak287/trends/fixed_loc"
EARLY = {"UW.STAR", "UW.RCM", "UW.RCS", "UW.RER", "UW.FMW", "UW.LON", "UW.LO2", "UW.RVC", "CC.OBSR", "CC.PANH"}
KEEP = None


def init(keep=None):
    global KEEP
    KEEP = keep if keep is not None else set(pd.read_csv("/data/wsd01/ak287/trends/old_labels/labels.csv", usecols=["id"]).id)


def one_day(d, stations=EARLY, out_dir=OUT):
    import locate as LO
    G = LO.setup()
    LC = G["LC"]
    day = os.path.basename(d)
    out = os.path.join(out_dir, day + ".csv")
    if os.path.exists(out):
        return None
    rd = lambda f: pd.read_csv(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 1 else pd.DataFrame()
    cand, et = rd("cand.csv"), rd("env_times.csv")
    ids = set()
    for x in (cand, et):
        if len(x):
            ids |= set(x.id) & KEEP
    if not ids:
        pd.DataFrame(columns=["id"]).to_csv(out, index=False)
        return day, 0
    ev = pd.read_csv(os.path.join(LO.RELABEL, day, "events.csv"))[["id", "tref"]]
    T = ev.set_index("id").tref.pipe(pd.to_datetime, utc=True, format="ISO8601")
    prep = {}
    for k, x in (("cand", cand), ("et", et)):
        if len(x):
            x = x[x.id.isin(ids)]
            x = x.assign(ns=x.net + "." + x.sta)
            x = x[x.ns.isin(stations)]
            x = LO.drop_bad(x, x.id.map(T)).merge(G["sta"], on=["net", "sta"])
            prep[k] = dict(list(x.groupby("id")))
        else:
            prep[k] = {}
    rows = []
    for i in sorted(ids):
        r = dict(id=i)
        a = LC.pick_loc(prep["cand"][i], boot=0) if i in prep["cand"] else None
        e = LC.time_loc(prep["et"][i].assign(t=prep["et"][i].t_env_onset)) if i in prep["et"] else None
        for tag, res in (("a4", a), ("env", e)):
            if res:
                r.update({f"{tag}_lat": round(res["lat"], 5), f"{tag}_lon": round(res["lon"], 5), f"{tag}_n_sta": res["n_sta"],
                          f"{tag}_gap_deg": round(res["gap_deg"], 1)})
        m = LC.median_loc([(r.get(f"{t}_lat"), r.get(f"{t}_lon")) for t in ("a4", "env") if f"{t}_lat" in r])
        if m:
            r.update(lat=round(m[0], 5), lon=round(m[1], 5), n_methods=m[2])
        rows.append(r)
    pd.DataFrame(rows).to_csv(out, index=False)
    return day, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--procs", type=int, default=10)
    ap.add_argument("--start", default="2010-01-01"); ap.add_argument("--end", default="2026-01-01")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    days = [os.path.join(LOC, d) for d in pd.date_range(a.start, a.end, inclusive="left").strftime("%Y-%m-%d")
            if os.path.exists(os.path.join(LOC, d, "DONE"))]
    t = time.time()
    with Pool(a.procs, init) as p:
        for r in p.imap_unordered(one_day, days):
            if r:
                print(r[0], r[1], f"{time.time() - t:.0f} s", flush=True)
    fs = sorted(glob.glob(os.path.join(OUT, "????-??-??.csv")))
    pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 4]).to_csv(os.path.join(OUT, "all.csv"), index=False)
    print("FIXED_DONE", flush=True)


if __name__ == "__main__":
    main()
