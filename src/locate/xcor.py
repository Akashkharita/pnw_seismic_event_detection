"""env-loc (enveloc XCOR) locations from the envelopes extract.py saved (days/<date>/env.npz), one day at a time.

    ~/miniconda3/envs/enveloc/bin/python src/locate/xcor.py --out /data/wsd01/ak287/locate --start 2016-06-01 --end 2016-07-01
Out: days/<date>/xcor.csv (id, lat, lon, depth_km, n, stations); skips days that already have it.
--ids: a CSV with column id to keep (extract.py --ids); default: every event with envelopes.
"""
import os, sys, argparse, time
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from pick_summit import STATIONS                     # noqa: E402
KEEP = None                                           # --ids: only these events
LOC_STATIONS = set(filter(None, os.environ.get("LOC_STATIONS", "").split(",")))   # net.sta to use; empty: all


def init(ids):
    global KEEP
    KEEP = set(pd.read_csv(ids).id) if ids else None


def one_day(d):
    import envmethods as E
    from obspy import Trace, Stream, UTCDateTime
    from obspy.core.util import AttribDict
    f = os.path.join(d, "env.npz")
    if not os.path.exists(f) or os.path.exists(os.path.join(d, "xcor.csv")):
        return None
    z = np.load(f)
    by = {}
    for k in z.files:
        eid, ns, off, snr = k.split("|")
        if KEEP is not None and eid not in KEEP or LOC_STATIONS and ns not in LOC_STATIONS:
            continue
        by.setdefault(eid, []).append((ns, float(off), z[k]))
    rows = []
    for eid, lst in by.items():
        st = Stream()
        for ns, off, data in sorted(lst):
            net, sta = ns.split(".")
            la, lo, el = STATIONS[ns]
            tr = Trace(data.astype(np.float64), header=dict(network=net, station=sta, channel="EHZ", sampling_rate=E.FS_ENV,
                                                            starttime=UTCDateTime(2000, 1, 1) + off))
            tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el)
            st += tr
        r = E.xcor(st)
        rows.append(dict(id=eid, lat=r[0] if r else np.nan, lon=r[1] if r else np.nan, depth_km=r[2] if r else np.nan,
                         n=len(st), stations=" ".join(tr.stats.station for tr in st)))
    pd.DataFrame(rows, columns=["id", "lat", "lon", "depth_km", "n", "stations"]).to_csv(os.path.join(d, "xcor.csv"), index=False)
    return d, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/wsd01/ak287/locate")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--ids", help="CSV with column id: only these events (e.g. the su and px)")
    a = ap.parse_args()
    days = [os.path.join(a.out, "days", d) for d in pd.date_range(a.start, a.end, inclusive="left").strftime("%Y-%m-%d")]
    t = time.time()
    with Pool(a.procs, init, (a.ids,)) as p:
        for r in p.imap_unordered(one_day, [d for d in days if os.path.exists(os.path.join(d, "DONE"))]):
            if r:
                print(os.path.basename(r[0]), r[1], f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
