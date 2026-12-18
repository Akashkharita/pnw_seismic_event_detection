"""Station selection for the Rainier catalog (Wes Thelen's feedback, 23 Nov 2026): every CC/UW Z station within R_KM of
the summit, with distance, azimuth, years installed and noise level, so the detection network can be made uniform
(one station per group, within 20 km, no road sites).

Noise: N_DAYS days spread evenly over each station's 2010-2026 life; on each day two 10-minute windows, night (NIGHT_UTC,
~3-4 am local) and day (DAY_UTC, ~1-2 pm local). Per window: Welch PSD of the vertical (HH > BH > EH), in velocity
(counts / channel sensitivity), averaged in 1-3, 3-8 and 8-20 Hz, in dB re (m/s)^2/Hz. A window that holds an event
is not removed; the median over windows is robust to the few that do.
Per station: median dB per band and time of day, and day - night at 8-20 Hz (cultural noise: roads, people).

  ~/miniconda3/envs/surface/bin/python src/stations/station_noise.py inventory|noise|table
Out: /data/wsd01/ak287/stations/{inventory.csv, noise_windows.csv, station_table.csv}
"""
import os, sys, io, argparse, threading
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
W = "/data/wsd01/ak287/stations"
SUM = (46.85194, -121.76009)
R_KM = 25.0
N_DAYS = 30
NIGHT_UTC, DAY_UTC, WIN_S = 11, 21, 600
BANDS = {"b1_3": (1, 3), "b3_8": (3, 8), "b8_20": (8, 20)}
ROAD = {"ELBE", "KAVK", "GTWY", "WOW", "TAVI", "KAUT", "CRST", "TRON", "GRWR"}   # Wes's list
FDSN = "https://service.earthscope.org/fdsnws/station/1/query"


def km(la, lo):
    return np.hypot((np.asarray(lo) - SUM[1]) * 111.19 * np.cos(np.radians(SUM[0])), (np.asarray(la) - SUM[0]) * 111.19)


def inventory():
    import requests
    os.makedirs(W, exist_ok=True)
    r = requests.get(FDSN, params=dict(net="CC,UW", cha="?HZ", latitude=SUM[0], longitude=SUM[1], maxradius=R_KM / 111.19,
                                       level="channel", format="text", starttime="2010-01-01"), timeout=300)
    r.raise_for_status()
    c = pd.read_csv(io.StringIO(r.text), sep="|"); c.columns = [x.strip().lstrip("#").strip() for x in c.columns]
    c = c[c.Channel.str[0].isin(list("HBE")) & (c.Channel.str[1] == "H")]
    c["start"] = pd.to_datetime(c.StartTime, utc=True, format="ISO8601")
    c["end"] = pd.to_datetime(c.EndTime.fillna("2100-01-01"), utc=True, format="ISO8601")
    c.to_csv(os.path.join(W, "inventory.csv"), index=False)
    print(len(c), "channel epochs,", c.Station.nunique(), "stations")


def _one(args):
    ns, cha, scale, day, hour = args
    from obspy import UTCDateTime
    import scipy.signal as ss
    from other_volcanoes import raw_station
    a = UTCDateTime(day) + hour * 3600; b = a + WIN_S
    try:
        st = raw_station(ns, a, b).select(channel=cha)
    except Exception as ex:
        return dict(ns=ns, day=day, hour=hour, err=repr(ex)[:80])
    if not len(st):
        return dict(ns=ns, day=day, hour=hour, err="nodata")
    st.merge(fill_value=0); tr = st[0]
    x = tr.data.astype(np.float64)
    if len(x) < 0.9 * WIN_S * tr.stats.sampling_rate or np.mean(x == 0) > 0.01:
        return dict(ns=ns, day=day, hour=hour, err="gappy")
    fs = tr.stats.sampling_rate
    f, p = ss.welch(ss.detrend(x) / scale, fs=fs, nperseg=int(20 * fs))
    out = dict(ns=ns, cha=cha, day=day, hour=hour, fs=fs)
    for k, (f1, f2) in BANDS.items():
        m = (f >= f1) & (f < min(f2, 0.45 * fs))
        out[k] = float(10 * np.log10(np.mean(p[m]))) if m.any() else np.nan
    return out


def noise(procs=8):
    import relabel_stream
    C = pd.read_csv(os.path.join(W, "inventory.csv"), parse_dates=["start", "end"])
    jobs = []
    for (net, sta), g in C.groupby(["Network", "Station"]):
        t0 = max(g.start.min(), pd.Timestamp("2010-01-01", tz="UTC")); t1 = min(g.end.max(), pd.Timestamp("2026-11-20", tz="UTC"))
        if t1 <= t0:
            continue
        days = pd.date_range(t0.normalize() + pd.Timedelta(1, "D"), t1.normalize() - pd.Timedelta(1, "D"), periods=N_DAYS).normalize().unique()
        for d in days:
            e = g[(g.start <= d) & (g.end > d + pd.Timedelta(1, "D"))]
            if not len(e):
                continue
            e = e.assign(r=e.Channel.str[0].map({"H": 0, "B": 1, "E": 2})).sort_values("r").iloc[0]
            if not (str(e.ScaleUnits).strip().upper() == "M/S" and e.Scale > 0):
                continue
            for h in (NIGHT_UTC, DAY_UTC):
                jobs.append((f"{net}.{sta}", e.Channel, float(e.Scale), str(d.date()), h))
    print(len(jobs), "windows", flush=True)
    rows = []
    with Pool(procs, initializer=lambda: setattr(relabel_stream, "IRIS_LOCK", threading.Semaphore(2))) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, jobs, chunksize=4)):
            rows.append(r)
            if i % 200 == 0:
                print(i, r, flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(W, "noise_windows.csv"), index=False)
    print("NOISE_DONE", flush=True)


def table():
    C = pd.read_csv(os.path.join(W, "inventory.csv"), parse_dates=["start", "end"])
    N = pd.read_csv(os.path.join(W, "noise_windows.csv"))
    N = N[N.get("err").isna()] if "err" in N else N
    S = C.groupby(["Network", "Station"]).agg(lat=("Latitude", "first"), lon=("Longitude", "first"), elev_m=("Elevation", "first"),
                                              start=("start", "min"), end=("end", "max"), chans=("Channel", lambda s: " ".join(sorted(set(s))))).reset_index()
    S["ns"] = S.Network + "." + S.Station
    S["d_km"] = km(S.lat, S.lon).round(1)
    S["az"] = (np.degrees(np.arctan2((S.lon - SUM[1]) * np.cos(np.radians(SUM[0])), S.lat - SUM[0])) % 360).round(0)
    S["open"] = S.end > pd.Timestamp("2026-11-01", tz="UTC")
    S["years"] = ((S.end.clip(upper=pd.Timestamp("2026-11-20", tz="UTC")) - S.start.clip(lower=pd.Timestamp("2010-01-01", tz="UTC"))).dt.days / 365.25).clip(lower=0).round(1)
    S["road"] = S.Station.isin(ROAD)
    for tod, h in (("night", NIGHT_UTC), ("day", DAY_UTC)):
        m = N[N.hour == h].groupby("ns")[list(BANDS)].median().add_suffix(f"_{tod}")
        S = S.merge(m, left_on="ns", right_index=True, how="left")
    S["n_win"] = S.ns.map(N.groupby("ns").size()).fillna(0).astype(int)
    S["cultural_db"] = (S.b8_20_day - S.b8_20_night).round(1)
    # groups: every pair within a group closer than GROUP_KM (complete linkage; single linkage chains the SW flank)
    from scipy.cluster.hierarchy import fcluster, linkage
    xy = np.c_[(S.lon - SUM[1]) * 111.19 * np.cos(np.radians(SUM[0])), (S.lat - SUM[0]) * 111.19]
    S["group"] = fcluster(linkage(xy, "complete"), t=GROUP_KM, criterion="distance")
    S = S.sort_values("d_km")
    S.to_csv(os.path.join(W, "station_table.csv"), index=False)
    pd.set_option("display.width", 250)
    print(S[["ns", "d_km", "az", "start", "open", "years", "road", "group", "n_win", "b1_3_night", "b3_8_night", "b8_20_night", "cultural_db"]].round(1).to_string())


GROUP_KM = 3.0

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["inventory", "noise", "table"]); ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    dict(inventory=inventory, noise=lambda: noise(a.procs), table=table)[a.step]()
