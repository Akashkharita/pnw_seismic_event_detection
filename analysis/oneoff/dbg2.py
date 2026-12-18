import sys, numpy as np, pandas as pd, obspy
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
from relabel_stream import read_station, utc
from event_net import PRE, POST
from pnwstore import WaveformClient
ev = pd.read_csv("/data/wsd01/ak287/relabel/days/2022-01-19/events.csv").set_index("id"); t = utc(ev.loc["v2_967721", "tref"])
raw = read_station("UW.LO2", "2022-01-19"); a, b = t - PRE - 20, t + POST + 20
x = raw.slice(a, b).copy()[0].data
y = WaveformClient().get_waveforms(network="UW", station="LO2", channel="?H?", location="*", starttime=a, endtime=b)[0].data
print(x.dtype, y.dtype, x[:8], y[:8])
for lag in range(-3, 4):
    e = (x[lag:] == y[:len(y) - lag]).mean() if lag >= 0 else (x[:lag] == y[-lag:]).mean()
    print("lag", lag, "frac equal", e)
cl = WaveformClient()
for sta in ["LON", "LO2"]:
    try:
        r2 = cl.get_waveforms(network="UW", station=sta, channel="?H?", location="*", starttime=t.__class__("2022-01-19"), endtime=t.__class__("2022-01-19T23:59:59.99"))
        z = r2.slice(a, b)[0].data
        print("day read", sta, r2[0].id, "== slice of my raw:", np.array_equal(z, x), " == window read:", np.array_equal(z, y))
    except Exception as ex: print(sta, ex)
w = cl.get_waveforms(network="UW", station="LON", channel="?H?", location="*", starttime=a, endtime=b)
print("LON window read", w, "== LO2 window read:", np.array_equal(w[0].data, y), "== LO2 day slice:", np.array_equal(w[0].data, x))
from obspy.clients.fdsn import Client
ir = Client("IRIS").get_waveforms("UW", "LO2", "*", "EHZ", a, b); print(ir)
ir.merge(); i = ir[0].data
n = min(len(i), len(x))
print("IRIS == day slice:", (i[:n] == x[:n]).mean(), " IRIS == window read:", (i[:n] == y[:n]).mean())
for lag in range(-3, 4):
    print(lag, (i[max(lag,0):n+min(lag,0)] == y[max(-lag,0):n-max(lag,0)]).mean() if True else 0)
# search x (day slice) for y's first 2000 samples
seg = y[5000:7000]
for L in range(-20000, 20001):
    s = 5000 + L
    if s < 0 or s + 2000 > len(x): continue
    if np.array_equal(x[s:s + 2000], seg):
        print("day slice == window read shifted by", L, "samples"); break
else:
    print("no exact shift within 200 s")
full = raw.select(channel="EHZ"); print([ (tr.stats.starttime, tr.stats.npts) for tr in full])
r3 = obspy.read("/data/wd03/PNW2022/UW/2022/019/LO2.UW.2022.019") if False else None
