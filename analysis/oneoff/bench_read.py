import sys, time, json, warnings; sys.path.insert(0, "src"); warnings.filterwarnings("ignore")
from obspy import UTCDateTime
from pnwstore import WaveformClient
from daily_detection_gpu import clean_stream, envelope_ms
t0 = UTCDateTime("2020-07-28"); t1 = t0 + 86399.99
L = json.load(open("logs/mt_rainier_detections/20200728_0000_20200728_2359/stations_20200728_0000.json"))
cl = WaveformClient()
for s in L:
    for rep in range(2):
        a = time.time(); st = cl.get_waveforms(network=s["net"], station=s["sta"], channel=s["chn"] + "*", location="*", starttime=t0, endtime=t1)
        b = time.time(); n = len(st); st = clean_stream(st) if n else st; c = time.time(); env = envelope_ms(st) if len(st) else None; d = time.time()
    print(f'{s["net"]}.{s["sta"]:5s} {s["chn"]}  traces {n:3d} -> {len(st)} ch  read {b-a:5.2f}  clean {c-b:5.2f}  env {d-c:4.2f}  total {d-a:5.2f} s', flush=True)
