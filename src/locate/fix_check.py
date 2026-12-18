"""Window-timing fix (extract.py AMP_GRID=dense, ENV_PRE=40; locate.py windows from the envelope onset): old v3 run vs the
fix on the test days (ESEC days + 2025-08-11), 2 Dec 2026.
  truth    ESEC Rainier mass movements since 2010 (no flows) matched to the v3 event whose onset is within -60 .. +150 s of
           the ESEC start (largest n_sta), and uw62169196 against its PNSN location; error per method, old vs new
  coverage every event of the test days: share located per method, old vs new; where window 0 went (amp_w0_s)
  shift    distance between old and new location per method (events located by both)
  ~/miniconda3/envs/surface/bin/python src/locate/fix_check.py [--new /data/wsd01/ak287/locate_v3fix]
Out: <new>/fix_check.json
"""
import os, json, argparse
import numpy as np, pandas as pd

R0 = "/home/ak287/pnw_seismic_event_detection"
OLD = "/data/wsd01/ak287/locate_v3"
M = ["onset_median", "a4", "env_onset", "enveloc", "centroid_median", "env_peak", "amp_max_snr2", "amp_first_snr2", "amp_max"]
WES = dict(t="2025-08-11T09:03:45", lat=46.860333, lon=-121.743)
km = lambda la, lo, la0, lo0: np.hypot((la - la0) * 111.19, (lo - lo0) * 111.19 * np.cos(np.radians(46.85)))


def load(root, days):
    L = [pd.read_csv(os.path.join(root, "days", d, "locations.csv")) for d in days if os.path.exists(os.path.join(root, "days", d, "locations.csv"))]
    return pd.concat(L, ignore_index=True) if L else pd.DataFrame()


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--new", default="/data/wsd01/ak287/locate_v3fix"); a = ap.parse_args()
    days = sorted(d for d in os.listdir(os.path.join(a.new, "days")) if os.path.exists(os.path.join(a.new, "days", d, "locations.csv")))
    N, O = load(a.new, days), load(OLD, days)
    res = dict(days=days, n_events=len(N))
    res["coverage"] = {m: dict(old=round(float(O[f"{m}_lat"].notna().mean()), 3) if f"{m}_lat" in O else 0,
                               new=round(float(N[f"{m}_lat"].notna().mean()), 3) if f"{m}_lat" in N else 0) for m in M}
    res["amp_w0_s"] = N.amp_w0_s.value_counts().sort_index().to_dict() if "amp_w0_s" in N else {}
    J = O.merge(N, on="id", suffixes=("_o", "_n"))
    res["shift_km"] = {}
    for m in M:
        if f"{m}_lat_o" in J and f"{m}_lat_n" in J:
            q = J.dropna(subset=[f"{m}_lat_o", f"{m}_lat_n"])
            d = km(q[f"{m}_lat_n"], q[f"{m}_lon_n"], q[f"{m}_lat_o"], q[f"{m}_lon_o"])
            res["shift_km"][m] = dict(n=len(q), median=round(float(d.median()), 2), share_gt_1km=round(float((d > 1).mean()), 3))
    # truth
    e = pd.read_csv(f"{R0}/src/mount_rainier_events_from_esec.txt", sep="|")
    e["t"] = pd.to_datetime(e.starttime, format="%Y_%m_%d %H%M%S", utc=True)
    e = e[(e.t >= "2010-01-01") & ~e.type.str.contains("flow|flood")]
    T = pd.concat([e[["eventid", "t", "latitude", "longitude", "type"]].rename(columns={"latitude": "lat0", "longitude": "lon0"}),
                   pd.DataFrame([dict(eventid="uw62169196", t=pd.Timestamp(WES["t"], tz="UTC"), lat0=WES["lat"], lon0=WES["lon"], type="PNSN su")])])
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "n_sta"])
    c["t"] = pd.to_datetime(c.onset_utc, utc=True, format="ISO8601"); c["id"] = "v2_" + c.event_id.astype(str)
    rows = []
    for r in T.itertuples():
        m = c[(c.t >= r.t - pd.Timedelta(60, "s")) & (c.t <= r.t + pd.Timedelta(150, "s"))]
        if not len(m):
            continue
        vid = m.loc[m.n_sta.idxmax(), "id"]
        for tag, X in [("old", O), ("new", N)]:
            x = X[X.id == vid]
            if not len(x):
                continue
            x = x.iloc[0]; d = dict(eventid=r.eventid, type=r.type, id=vid, run=tag)
            for k in M:
                d[k] = round(float(km(x[f"{k}_lat"], x[f"{k}_lon"], r.lat0, r.lon0)), 2) if f"{k}_lat" in x and pd.notna(x[f"{k}_lat"]) else np.nan
            d["amp_w0_s"] = x.get("amp_w0_s", np.nan)
            rows.append(d)
    E = pd.DataFrame(rows)
    E.to_csv(os.path.join(a.new, "fix_check_truth.csv"), index=False)
    res["truth"] = {}
    for k in M:
        p = E.pivot_table(index="eventid", columns="run", values=k)
        both = p.dropna() if {"old", "new"} <= set(p.columns) else pd.DataFrame()
        res["truth"][k] = dict(n_old=int(p.get("old", pd.Series(dtype=float)).notna().sum()), n_new=int(p.get("new", pd.Series(dtype=float)).notna().sum()),
                               med_old=round(float(p["old"].median()), 2) if "old" in p else None,
                               med_new=round(float(p["new"].median()), 2) if "new" in p else None,
                               both_n=len(both), both_med_old=round(float(both.old.median()), 2) if len(both) else None,
                               both_med_new=round(float(both.new.median()), 2) if len(both) else None)
    res["wes"] = E[E.eventid == "uw62169196"].set_index("run")[M + ["amp_w0_s"]].to_dict("index")
    json.dump(res, open(os.path.join(a.new, "fix_check.json"), "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "days"}, indent=1, default=str))


if __name__ == "__main__":
    main()
