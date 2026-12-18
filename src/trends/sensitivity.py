"""Why the old-network rule catches more PNSN earthquakes in later years (0.72 in 2010, 0.95 in 2023-24): sensors,
association, or the PNSN reference itself? (ledger claim C14 / C16)

Reference: PNSN earthquakes within 20 km of the summit, on days all four old sites are usable (old_trend.old_rule).
Per year and magnitude bin:
  (a) raw: the share of PNSN eq with a detection (any class) at each old site whose peak falls in t0-30 .. t0+70 s,
      from the GPU detection files, minus the chance share in the same window 600 s earlier. Independent of the
      association, so a step here is the station itself (sensor, noise);
  (b) attached: the share whose matched catalog event lists that site among its detecting stations;
  (c) caught: the share matched to a catalog event with >= 3 old sites (the old rule).
  A rise in (b)/(c) without one in (a) points at the association; a step in (a) at a sensor date points at the sensor.
  (d) the PNSN magnitude scale against raw amplitudes at UW.LON and UW.LO2 (no station terms): per year, the median
      of PNSN M - 0.84 log10 amp. A drift here with flat (a) points at the reference.

  (e) recount with the two old sites whose sensors never changed (UW.RCS and UW.LO2, both EHZ 2010-2025): events both
      detected, on days both usable; its catch share of PNSN M >= 1 should then stay flat.

  ~/miniconda3/envs/surface/bin/python src/trends/sensitivity.py
Out: data/trends/sensitivity.txt, sensitivity.json
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import old_rule, factor, TR, SITE, K_OLD

DET = os.path.join(HERE, "..", "..", "data", "detection_gpu")
SITES = {"RCS": ["UW.RCS"], "RER": ["UW.RER"], "FMW": ["UW.FMW"], "LON": ["UW.LON", "UW.LO2"]}
W0, W1, CTRL = -30, 70, -600
MBINS = [(0.5, 1.0), (1.0, 1.5), (1.5, 9)]


def dets(args):
    """Peak times (s since epoch) of all detections at one station-day."""
    ns, day = args
    net, sta = ns.split(".")
    fs = glob.glob(os.path.join(DET, day[:4], f"{net}.{sta}_{day.replace('-', '')}_*_events.csv"))
    out = []
    for f in fs:
        try:
            x = pd.read_csv(f, usecols=["peak_time"])
            out.append(pd.to_datetime(x.peak_time, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
        except Exception:
            pass
    return ns, day, (np.concatenate(out) if out else np.empty(0))


def pair(E):
    st = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    E = E.merge(st[["id", "stations"]], on="id", how="left")
    E["pair"] = E.stations.fillna("").map(lambda x: {"UW.RCS", "UW.LO2"} <= set(x.split(",")))
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    u = sd[sd.usable & (sd.net + "." + sd.sta).isin(["UW.RCS", "UW.LO2"])].groupby("day").sta.nunique()
    both = pd.DatetimeIndex(sorted(u[u == 2].index))
    X = E[E.pair & E.dayt.isin(both)]
    yrs = range(2010, 2026)
    nd = pd.Series(1, index=both).groupby(both.year).sum().reindex(yrs, fill_value=0)
    ok = [y for y in yrs if nd[y] >= 60]
    rate = lambda x: {y: round(float((x.year == y).sum() / nd[y]), 3) for y in ok}
    q = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    q = q[(q.etype == "eq") & (q.dist <= 20) & (q.mag >= 1)].copy()
    q["dayt"] = pd.to_datetime(q.t, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
    q = q[q.dayt.isin(both)]
    ids = set(X.id)
    R = {"su": rate(X[X.old_label == "su"]), "su_S-6.6": rate(X[(X.old_label == "su") & (X.S >= -6.6)]),
         "eq_S-6.6": rate(X[(X.old_label == "eq") & (X.S >= -6.6)]), "pnsn_M1": {y: round(float((q.year == y).sum() / nd[y]), 3) for y in ok}}
    return dict(days={y: int(nd[y]) for y in yrs}, rates=R, factors={k: factor(v) for k, v in R.items()},
                catch={y: round(float(q[q.year == y].cat_id.isin(ids).mean()), 2) for y in ok})


def main():
    E, O, full = old_rule()
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    p = p[(p.etype == "eq") & (p.dist <= 20) & (p.mag >= 0.5)].copy()
    p["tt"] = pd.to_datetime(p.t, utc=True, format="ISO8601")
    p["dayt"] = p.tt.dt.tz_localize(None).dt.normalize()
    p = p[p.dayt.isin(full) & (p.year <= 2025)].reset_index(drop=True)
    p["t0"] = p.tt.astype("int64") / 1e9
    st = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    p = p.merge(st[["id", "stations"]], left_on="cat_id", right_on="id", how="left")
    p["stations"] = p.stations.fillna("")
    days = sorted(p.dayt.dt.strftime("%Y-%m-%d").unique())
    jobs = [(ns, d) for d in days for v in SITES.values() for ns in v]
    with Pool(16) as pool:
        D = {(ns, d): t for ns, d, t in pool.imap_unordered(dets, jobs, chunksize=20)}
    day_s = p.dayt.dt.strftime("%Y-%m-%d")
    for s, nss in SITES.items():
        hit, ctl = np.zeros(len(p), bool), np.zeros(len(p), bool)
        for i, (t0, d) in enumerate(zip(p.t0, day_s)):
            for ns in nss:
                t = D.get((ns, d), np.empty(0))
                hit[i] |= bool(((t >= t0 + W0) & (t <= t0 + W1)).any())
                ctl[i] |= bool(((t >= t0 + CTRL + W0) & (t <= t0 + CTRL + W1)).any())
        p[f"raw_{s}"], p[f"ctl_{s}"] = hit, ctl
        p[f"att_{s}"] = p.stations.map(lambda x: any(ns in x.split(",") for ns in nss))
    p["n_old"] = p.stations.map(lambda x: len({SITE[k] for k in x.split(",") if k in SITE}))
    p["matched"] = p.cat_id.notna()
    p["caught"] = p.n_old >= K_OLD

    yrs = list(range(2010, 2026))
    res, T = {}, [f"PNSN eq <= 20 km, M >= 0.5, on days all 4 old sites usable: {len(p)} (window t0{W0:+d}..{W1:+d} s, chance window {CTRL} s earlier)"]
    for lo, hi in MBINS:
        g = p[(p.mag >= lo) & (p.mag < hi)]
        key = f"M{lo}-{hi if hi < 9 else ''}"
        r = {}
        for y in yrs:
            h = g[g.year == y]
            if len(h) < 8:
                continue
            r[y] = dict(n=len(h), matched=round(h.matched.mean(), 2), caught=round(h.caught.mean(), 2),
                        **{f"raw_{s}": round(h[f"raw_{s}"].mean() - h[f"ctl_{s}"].mean(), 2) for s in SITES},
                        **{f"att_{s}": round(h[f"att_{s}"].mean(), 2) for s in SITES})
        res[key] = r
        T.append(f"\n{key}: per year  n | matched caught | raw (minus chance) RCS RER FMW LON | attached RCS RER FMW LON")
        for y, v in r.items():
            T.append(f"  {y} {v['n']:4d} | {v['matched']:.2f} {v['caught']:.2f} | " + " ".join(f"{v['raw_' + s]:.2f}" for s in SITES)
                     + " | " + " ".join(f"{v['att_' + s]:.2f}" for s in SITES))
    chance = {s: round(p[f"ctl_{s}"].mean(), 3) for s in SITES}
    T.append("\nchance share per site (window 600 s earlier): " + json.dumps(chance))

    # (d) PNSN magnitude scale against raw amplitude at LON / LO2
    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet", columns=["id", "station", "amp", "snr_db"])
    A = A[A.station.astype(str).isin(["UW.LON", "UW.LO2"]) & (A.snr_db >= 10) & A.id.isin(set(p.cat_id.dropna()))]
    A["la"] = np.log10(A.amp.astype(float))
    q = A.merge(p[["cat_id", "mag", "year", "dist"]], left_on="id", right_on="cat_id")
    q["station"] = q.station.astype(str)
    mscale = {}
    T.append("\n(d) median PNSN M - 0.84 log10 amp (raw, no station term), per year; drift = PNSN scale or station gain")
    for s in ["UW.LON", "UW.LO2"]:
        g = q[q.station == s]
        mscale[s] = {y: round(float((h.mag - 0.84 * h.la).median()), 2) for y, h in g.groupby("year") if len(h) >= 8}
        T.append(f"  {s}: " + " ".join(f"{y % 100:02d}:{v}" for y, v in mscale[s].items()))
    both = q.pivot_table(index="id", columns="station", values="la", aggfunc="first").dropna()
    both = both.join(q.drop_duplicates("id").set_index("id").year)
    lon_lo2 = {y: round(float((h["UW.LON"] - h["UW.LO2"]).median()), 2) for y, h in both.groupby("year") if len(h) >= 8}
    T.append("  LON - LO2 log amp on the same events (same site, two sensors): " + " ".join(f"{y % 100:02d}:{v}" for y, v in lon_lo2.items()))
    pr = pair(E)
    T.append("\n(e) RCS + LO2 only (sensors unchanged), per day both usable; 15-year factor [90% range]")
    T.append("  catch share of PNSN M>=1 <= 20 km: " + " ".join(f"{y % 100:02d}:{v}" for y, v in pr["catch"].items()))
    for k, v in pr["factors"].items():
        T.append(f"  {k}: x{v['f']} [{v['lo']}-{v['hi']}]  " + " ".join(f"{y % 100:02d}:{r}" for y, r in pr["rates"][k].items()))
    json.dump(dict(bins=res, chance=chance, mscale=mscale, lon_lo2=lon_lo2, window=[W0, W1], n=len(p), pair=pr),
              open(os.path.join(TR, "sensitivity.json"), "w"), default=lambda o: None if o != o else (int(o) if isinstance(o, np.integer) else float(o)))
    open(os.path.join(TR, "sensitivity.txt"), "w").write("\n".join(T))
    print("\n".join(T))


if __name__ == "__main__":
    main()
