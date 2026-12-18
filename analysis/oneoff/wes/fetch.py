# Raw waveforms (all channels) for uw62169196 at every AmpLoc / v1-detecting station, 09:00:00-09:10:00 UTC.
import sys, io, threading, yaml
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
import relabel_stream as R, obspy
from obspy import UTCDateTime
R.IRIS_LOCK = threading.Semaphore(4)
cfg = yaml.safe_load(open("/home/ak287/pnw_seismic_event_detection/src/amploc-1.0.0/config/rainier_config_full.yaml"))
sta = sorted({n.rsplit(".", 2)[0].rstrip(".") for n in cfg["nslc"]} | {"UW.LO2", "UW.LON", "UW.RCS", "UW.RCM", "UW.STAR", "UW.FMW", "UW.RER", "UW.RVC", "CC.CARB", "CC.CRBN"})
a, b = UTCDateTime("2025-08-11T09:00:00"), UTCDateTime("2025-08-11T09:10:00")
st = obspy.Stream()
for ns in sta:
    net, s = ns.split(".")[:2]
    try:
        buf = R.iris_get(net, s, a, b)
        if buf:
            x = obspy.read(io.BytesIO(buf)).trim(a, b); st += x; print(ns, len(x), sorted({t.stats.channel for t in x}))
        else:
            print(ns, "none")
    except Exception as ex:
        print(ns, "ERR", repr(ex)[:80])
st.write("raw.mseed", format="MSEED")
