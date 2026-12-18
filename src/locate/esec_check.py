"""Check the catalog location pipeline against surfcat's ESEC location test (49 events with a reference location).

  picks   (seisbench-310 + surfcat on PYTHONPATH, GPU) a4 candidate picks per ESEC event and station, two ways:
            surfcat   every station, 600 s from start-180 s, search start-60 .. +150 s (as esec_locate.pick)
            catalog   only the stations within 22 km of the Rainier summit (pick_summit.STATIONS) and the window the
                      catalog run uses around tref = start + 25 s (T_OFF of relabel_stream.py)
  locate  (surface env) pick_loc on both; compare with surfcat's own a4 / 3d_assoc locations and with ESEC.
Out: /data/wsd01/ak287/locate/esec/{picks,locations}.csv
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SC = "/home/ak287/surfcat"
OUT = "/data/wsd01/ak287/locate/esec"
T_OFF = 25
PRE, POST = 150, 210            # catalog window around tref, s (a4 needs minutes of context)
SEARCH = (-85, 125)             # = ESEC start -60 .. +150 with tref = start + 25


def picks():
    from obspy import read, UTCDateTime
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(SC, "scripts")); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
    import esec_locate as L
    from a4 import A4, SR
    from pick_summit import STATIONS
    near = {tuple(k.split(".")) for k in STATIONS}
    a = A4()
    ev = pd.read_csv(os.path.join(SC, "data/esec_loc/events.csv"), parse_dates=["start"])
    rows = []
    for r in ev.itertuples():
        p = os.path.join(SC, "data/esec_loc/waveforms", str(r.eventid), "event.mseed")
        if not os.path.exists(p):
            continue
        st, start = read(p), UTCDateTime(r.start.to_pydatetime())
        for how, t0, n, lo, hi, keep in [("surfcat", start - 180, 600 * SR, 120 * SR, 330 * SR, None),
                                         ("catalog", start + T_OFF - PRE, (PRE + POST) * SR,
                                          (PRE + SEARCH[0]) * SR, (PRE + SEARCH[1]) * SR, near)]:
            X = L.to_arrays(st, t0, n)
            if keep is not None:
                X = {k: v for k, v in X.items() if k in keep}
            if not X:
                continue
            keys = list(X)
            P = a.probs(np.stack([X[k] for k in keys]))
            for (net, sta), pe in zip(keys, P):
                at, pv = a.candidates(pe, lo, hi)
                if len(at):
                    jb = at[np.argmax(pv)]
                    for j, v in zip(at, pv):
                        rows.append(dict(eventid=r.eventid, how=how, net=net, sta=sta, t_rel=(t0 - start) + j / SR,
                                         p=round(float(v), 3), best=bool(j == jb)))
        print(r.eventid, r.name, flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "picks.csv"), index=False)


def locate():
    sys.path.insert(0, HERE)
    import locators as LC
    sta = LC.stations()
    ev = pd.read_csv(os.path.join(SC, "data/esec_loc/events.csv"), parse_dates=["start"]).set_index("eventid")
    pk = pd.read_csv(os.path.join(OUT, "picks.csv")).merge(sta, on=["net", "sta"])
    ref = pd.read_csv(os.path.join(SC, "data/esec_loc/locations.csv")).query("method == 'a4' and variant == '3d_assoc'").set_index("eventid")
    rows = []
    for (eid, how), g in pk.groupby(["eventid", "how"]):
        r = LC.pick_loc(g.rename(columns={"t_rel": "t"}))
        e = ev.loc[eid]
        row = dict(eventid=eid, name=e["name"], how=how)
        if r:
            row.update(r)
            x, y = LC.L.km_xy(r["lat"], r["lon"], e.latitude, e.longitude)
            row["err_km"] = float(np.hypot(x, y))
            if eid in ref.index:
                x, y = LC.L.km_xy(r["lat"], r["lon"], ref.loc[eid, "lat"], ref.loc[eid, "lon"])
                row["vs_surfcat_km"] = float(np.hypot(x, y))
        rows.append(row)
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "locations.csv"), index=False)
    print(d.groupby("how")[["err_km", "vs_surfcat_km"]].describe(percentiles=[.5, .75]).round(2).T.to_string())
    print("surfcat a4 3d_assoc err:", ref.err_km.describe(percentiles=[.5, .75]).round(2).to_dict())
    rr = d[d.name.str.contains("Rainier", na=False)]
    print("Rainier events only:\n", rr.groupby("how").err_km.describe(percentiles=[.5, .75]).round(2).to_string())
    print("surfcat on Rainier:", ref[ref.name.str.contains("Rainier", na=False)].err_km.describe(percentiles=[.5, .75]).round(2).to_dict())


def env():
    """(enveloc env) envelope times and XCOR locations per ESEC event, both ways."""
    from obspy import read, UTCDateTime
    sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
    import envmethods as E
    from pick_summit import STATIONS
    sta = pd.read_csv(os.path.join(SC, "data/esec_loc/stations.csv"))
    allc = {(r.net, r.sta): (r.lat, r.lon, r.elev_m) for r in sta.itertuples()}
    near = {k: v for k, v in allc.items() if f"{k[0]}.{k[1]}" in STATIONS}
    ev = pd.read_csv(os.path.join(SC, "data/esec_loc/events.csv"), parse_dates=["start"])
    T, X = [], []
    for r in ev.itertuples():
        p = os.path.join(SC, "data/esec_loc/waveforms", str(r.eventid), "event.mseed")
        if not os.path.exists(p):
            continue
        st, start = read(p), UTCDateTime(r.start.to_pydatetime())
        for how, coords in [("surfcat", allc), ("catalog", near)]:
            f, e = E.envelopes(st, start, coords)
            if e is None:
                continue
            T += [dict(t, eventid=r.eventid, how=how) for t in E.env_times(e, start)]
            x = E.xcor(e)
            X.append(dict(eventid=r.eventid, how=how, n=len(e), lat=x[0] if x else np.nan, lon=x[1] if x else np.nan))
        print(r.eventid, flush=True)
    pd.DataFrame(T).to_csv(os.path.join(OUT, "env_times.csv"), index=False)
    pd.DataFrame(X).to_csv(os.path.join(OUT, "xcor.csv"), index=False)


def env_locate():
    """(surface env) envelope-time locations and XCOR vs surfcat and ESEC."""
    sys.path.insert(0, HERE)
    import locators as LC
    sta = LC.stations()
    ev = pd.read_csv(os.path.join(SC, "data/esec_loc/events.csv")).set_index("eventid")
    ref = pd.read_csv(os.path.join(SC, "data/esec_loc/diag/locations_all.csv"))
    refx = pd.read_csv(os.path.join(SC, "data/esec_loc/enveloc.csv")).set_index("eventid")
    rt = pd.read_csv(os.path.join(SC, "data/esec_loc/diag/env_times.csv"))
    t = pd.read_csv(os.path.join(OUT, "env_times.csv"))
    m = t[t.how == "surfcat"].merge(rt, on=["eventid", "net", "sta"], suffixes=("", "_ref"))
    for c in ["t_env_onset", "t_env_peak", "t_env_centroid"]:
        print(c, "max |diff| vs surfcat:", float((m[c] - m[c + "_ref"]).abs().max()), "n", len(m))
    t = t.merge(sta, on=["net", "sta"])
    rows = []
    for (eid, how), g in t.groupby(["eventid", "how"]):
        e = ev.loc[eid]
        for meth, col in [("env_onset", "t_env_onset"), ("env_peak", "t_env_peak"), ("env_centroid", "t_env_centroid")]:
            r = LC.time_loc(g.assign(t=g[col]))
            if r:
                x, y = LC.L.km_xy(r["lat"], r["lon"], e.latitude, e.longitude)
                q = ref[(ref.eventid == eid) & (ref.method == meth)]
                v = np.nan
                if len(q):
                    x2, y2 = LC.L.km_xy(r["lat"], r["lon"], q.lat.iloc[0], q.lon.iloc[0]); v = float(np.hypot(x2, y2))
                rows.append(dict(eventid=eid, name=e["name"], how=how, method=meth, err_km=float(np.hypot(x, y)), vs_surfcat_km=v))
    x = pd.read_csv(os.path.join(OUT, "xcor.csv")).dropna(subset=["lat"])
    for r in x.itertuples():
        e = ev.loc[r.eventid]
        a, b = LC.L.km_xy(r.lat, r.lon, e.latitude, e.longitude)
        v = np.nan
        if r.eventid in refx.index and np.isfinite(refx.loc[r.eventid, "lat"]):
            a2, b2 = LC.L.km_xy(r.lat, r.lon, refx.loc[r.eventid, "lat"], refx.loc[r.eventid, "lon"]); v = float(np.hypot(a2, b2))
        rows.append(dict(eventid=r.eventid, name=e["name"], how=r.how, method="enveloc", err_km=float(np.hypot(a, b)), vs_surfcat_km=v))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "env_locations.csv"), index=False)
    print(d.groupby(["how", "method"])[["err_km", "vs_surfcat_km"]].median().round(2).assign(n=d.groupby(["how", "method"]).size()).to_string())
    rr = d[d.name.str.contains("Rainier", na=False)]
    print("Rainier only:\n", rr.groupby(["how", "method"]).err_km.describe(percentiles=[.5, .75])[["count", "50%", "75%", "max"]].round(2).to_string())


if __name__ == "__main__":
    {"picks": picks, "locate": locate, "env": env, "env_locate": env_locate}[sys.argv[1]]()
