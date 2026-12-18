import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
from relabel_stream import read_station, utc
from event_net import station_arrays, PRE, POST
from pnwstore import WaveformClient
from obspy import UTCDateTime
S, C = "/data/wsd01/ak287/relabel/days/2022-01-19", "/data/wsd01/ak287/relabel/check_2022-01-19"
q = pd.read_csv(f"{S}/qxn.csv").merge(pd.read_csv(f"{C}/qxn.csv"), on=["id", "station"], suffixes=("_s", "_o"))
q["d"] = np.abs(np.log10(q.amp_s / q.amp_o)); r = q.sort_values("d").iloc[-1]; print(r[["id", "station", "amp_s", "amp_o", "d"]].to_dict())
print("stations with big diff:", q[q.d > 0.01].station.value_counts().to_dict())
ev = pd.read_csv(f"{S}/events.csv").set_index("id"); t = utc(ev.loc[r.id, "tref"])
raw = read_station(r.station, "2022-01-19"); print(raw)
a, b = t - PRE - 20, t + POST + 20
s1 = raw.slice(a, b).copy(); print("slice", s1)
cl = WaveformClient(); net, sta = r.station.split(".")
s2 = cl.get_waveforms(network=net, station=sta, channel="?H?", location="*", starttime=a, endtime=b); print("pnwstore", s2)
for x, y in zip(sorted(s1, key=lambda t: t.id), sorted(s2, key=lambda t: t.id)):
    print(x.id, x.stats.starttime, y.stats.starttime, len(x), len(y), np.array_equal(x.data[:min(len(x), len(y))], y.data[:min(len(x), len(y))]))
A, B = station_arrays(s1, t), station_arrays(s2, t)
print("counts equal", np.array_equal(A[0], B[0]), "amp", A[2], B[2])
x, y = s1[0].data.astype(float), s2[0].data.astype(float)
for lag in range(-5, 6):
    if lag >= 0: e = np.abs(x[lag:] - y[:len(y) - lag]).max()
    else: e = np.abs(x[:lag] - y[-lag:]).max()
    print("lag", lag, "max|diff|", e)
print(x[:10], y[:10])
d = np.flatnonzero(x != y); print("n differ", len(d), d[:5], d[-5:])
