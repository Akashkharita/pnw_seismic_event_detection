# v1 ENVELOC (src/locate_events.py preprocess_and_locate) on uw62169196, and v2 ENVELOC from the catalog's env.npz.
import sys, io, contextlib, pickle, numpy as np, obspy
from obspy import Stream, Trace, UTCDateTime as T
from obspy.core.util import AttribDict
from obspy.signal.filter import envelope
from scipy.signal import hilbert
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain"); sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/locate")
from enveloc.core import XCOR
from pick_summit import STATIONS
import envmethods as EM
COORD = {}
for line in open("/home/ak287/pnw_seismic_event_detection/src/amploc-1.0.0/data/rainier/staInfo_rainier.txt"):
    if line[0] != "#":
        n, la, lo, el = line.strip().split("\t"); COORD[n.split(".")[1]] = (float(la), float(lo), float(el))
for ns, (la, lo, el) in STATIONS.items(): COORD.setdefault(ns.split(".")[1], (la, lo, el))
DET = "CARB COPP CRBN FMW LO2 MILD OBSR OPCH PANH PARA PR03 PR04 PR05 RCM RCS RER RUSH VOIT".split()
t0 = T("2025-08-11T09:02:50"); raw = obspy.read("raw.mseed").select(component="Z")
st = Stream()
for s in DET:
    x = raw.select(station=s)
    if not len(x): print("missing", s); continue
    x = x.select(channel=sorted({t.stats.channel for t in x})[0]).copy().trim(t0, t0 + 200)
    if x.get_gaps(): continue
    x.merge(method=1); st += x[0]
f = st.copy(); f.detrend("demean"); f.taper(max_percentage=None, max_length=5); f.resample(50.0); f.filter("bandpass", freqmin=1, freqmax=8, corners=3, zerophase=True)
def snr(tr):
    e = np.abs(hilbert(np.nan_to_num(tr.data.astype(float)))); return float(np.quantile(e, .99) / np.median(e))
SNR = {tr.stats.station: snr(tr) for tr in f}
f = Stream([tr for tr in f if SNR[tr.stats.station] >= 5])
e = f.copy()
for tr in e:
    if tr.stats.npts % 2 == 1: tr.trim(tr.stats.starttime, tr.stats.endtime + 1 / tr.stats.sampling_rate, pad=True, fill_value=0)
    tr.data = envelope(tr.data); tr.resample(5.0)
e.filter("lowpass", freq=0.2); a, b = f[0].stats.starttime + 10, f[0].stats.endtime - 10; f.trim(a, b); e.trim(a, b)
for tr in e:
    la, lo, el = COORD[tr.stats.station]; tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el)
XC = XCOR(e.copy(), plot=False, interact=False)
with contextlib.redirect_stdout(io.StringIO()): loc = XC.locate()
G = XC._grid; mis = np.reshape(np.array(XC.misfit), np.shape(G["LON"]), order="F")
print("v1 ENVELOC", loc.latitude, loc.longitude, "traces", len(e), "snr", {k: round(v, 1) for k, v in SNR.items()})
out = dict(v1=dict(lat=float(loc.latitude), lon=float(loc.longitude), snr=SNR, used=[t.stats.station for t in e],
                   env={t.stats.station: (t.data.copy(), float(t.stats.starttime - t0)) for t in e}, LAT=G["LAT"], LON=G["LON"], mis=mis, Cmin=XC.Cmin, mlag=XC._mlag))
# v2: the catalog's envelopes (extract.py, env.npz) exactly as xcor.py
z = np.load("/data/wsd01/ak287/locate/days/2025-08-11/env.npz"); EID = "v2_1492930"
st2 = Stream()
for k in sorted(f_ for f_ in z.files if f_.startswith(EID + "|")):
    _, ns, off, sn = k.split("|"); net, sta = ns.split("."); la, lo, el = STATIONS[ns]
    tr = Trace(z[k].astype(np.float64), header=dict(network=net, station=sta, channel="EHZ", sampling_rate=EM.FS_ENV, starttime=T(2000, 1, 1) + float(off)))
    tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el); st2 += tr
XC2 = XCOR(st2.copy(), plot=False, interact=False)
with contextlib.redirect_stdout(io.StringIO()): l2 = XC2.locate()
G2 = XC2._grid
out["v2"] = dict(lat=float(l2.latitude), lon=float(l2.longitude), used=[t.stats.station for t in st2], env={t.stats.station: (t.data.copy(), float(t.stats.starttime - T(2000, 1, 1))) for t in st2},
                 LAT=G2["LAT"], LON=G2["LON"], mis=np.reshape(np.array(XC2.misfit), np.shape(G2["LON"]), order="F"))
print("v2 ENVELOC", l2.latitude, l2.longitude, len(st2), out["v2"]["used"])
pickle.dump(out, open("enveloc.pkl", "wb"))
