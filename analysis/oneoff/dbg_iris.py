import sys, numpy as np, pandas as pd
sys.path.insert(0, "src/retrain")
import relabel_stream as R
from event_net import station_arrays, PRE, POST
from obspy.clients.fdsn import Client
from multiprocessing import Semaphore
R.init_worker(Semaphore(2))
O = "/data/wsd01/ak287/relabel"
q = pd.read_csv(f"{O}/days/2024-06-15/qxn.csv").merge(pd.read_csv(f"{O}/check_2024-06-15/qxn.csv"), on=["id","station","model"], suffixes=("_s","_o"))
q["d"] = np.abs(np.log10(q.amp_s/q.amp_o))
r = q.sort_values("d").iloc[-1]; print(r[["id","station","amp_s","amp_o","d"]].to_dict())
print(q.groupby("station").d.max().round(3).to_dict())
ev = pd.read_csv(f"{O}/days/2024-06-15/events.csv").set_index("id")
t = R.utc(ev.loc[r.id, "tref"]); a, b = t - PRE - 20, t + POST + 20
net, sta = r.station.split(".")
raw = R.read_station(r.station, "2024-06-15")
s1 = R.window(raw, a, b); s2 = Client("IRIS").get_waveforms(net, sta, "*", "?H?", a, b)
print(s1); print(s2)
for st in (s1, s2):
    x = station_arrays(st.copy(), t); print(x[2], np.abs(x[0]).max())
print("--- determinism / 1-sample")
s1b = s1.copy().trim(s2[0].stats.starttime, s2[0].stats.endtime)
for name, st in [("s1", s1), ("s1 again", s1), ("s1 trimmed", s1b), ("s2", s2), ("s2 again", s2)]:
    x = station_arrays(st.copy(), t); v = x[1].astype(float) * x[2]
    print(name, x[2], np.abs(v[2, 5500:7500]).max())
for tr1, tr2 in zip(s1b, s2):
    print(tr1.id, np.array_equal(tr1.data, tr2.data), tr1.stats.starttime == tr2.stats.starttime)
print("--- start times (ns)")
print("a", a.ns, "b", b.ns)
raw_full = R.window.__wrapped__ if hasattr(R.window, "__wrapped__") else None
import io, obspy
for buf in raw["2024-06-15"]:
    st = obspy.read(io.BytesIO(buf), starttime=a, endtime=b)
    for tr in st: print(tr.id, tr.stats.starttime.ns - a.ns, tr.stats.endtime.ns - b.ns, len(tr))
for tr in s2: print("iris", tr.id, tr.stats.starttime.ns - a.ns, tr.stats.endtime.ns - b.ns)
