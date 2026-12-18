import sys, time, numpy as np, pandas as pd
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/locate"); sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
import envmethods as E
from pick_summit import STATIONS
from obspy import Trace, Stream, UTCDateTime
from obspy.core.util import AttribDict
z = np.load("/data/wsd01/ak287/locate/days/2022-08-10/env.npz")
by = {}
for k in z.files:
    eid, ns, off, snr = k.split("|"); by.setdefault(eid, []).append((ns, float(off), z[k]))
def st_of(lst):
    st = Stream()
    for ns, off, data in sorted(lst):
        net, sta = ns.split("."); la, lo, el = STATIONS[ns]
        tr = Trace(data.astype(np.float64), header=dict(network=net, station=sta, channel="EHZ", sampling_rate=E.FS_ENV, starttime=UTCDateTime(2000, 1, 1) + off))
        tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el); st += tr
    return st
rng = np.random.default_rng(0)
for eid, lst in list(by.items())[:4]:
    t = time.time(); r0 = E.xcor(st_of(lst)); t1 = time.time() - t; ds = []
    for _ in range(10):
        k = np.unique(rng.choice(len(lst), len(lst), replace=True))
        if len(k) < 4: continue
        r = E.xcor(st_of([lst[i] for i in k]))
        if r and r0: ds.append(np.hypot((r[0]-r0[0])*110.57, (r[1]-r0[1])*76))
    print(eid, len(lst), r0, round(t1, 2), "s single;", round((time.time()-t)/11, 2), "s/draw", np.round(ds, 1))
