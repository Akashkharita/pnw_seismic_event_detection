# Download every station-day of the helicorder week (?H? channels, EarthScope token) into iris_cache/NET.STA/DATE.mseed.
import os, sys, json, glob
from concurrent.futures import ThreadPoolExecutor
sys.path.insert(0, "/home/ak287/pnw_seismic_event_detection/src/retrain")
import relabel_stream as R
from obspy import UTCDateTime
R.IRIS_CACHE = "/data/wsd01/ak287/helicorder/iris_cache"
import threading; R.IRIS_LOCK = threading.Semaphore(6)
jobs = []
for f in sorted(glob.glob("/data/wsd01/ak287/helicorder/station_lists/*/stations_*.json")):
    day = UTCDateTime(os.path.basename(f)[9:17])
    jobs += [(s["net"], s["sta"], day) for s in json.load(open(f))]
def one(j):
    net, sta, day = j
    try:
        b = R.iris_day(net, sta, day); return f"{net}.{sta} {day.date} {len(b) / 1e6:.1f} MB"
    except Exception as e:
        return f"{net}.{sta} {day.date} FAILED {e}"
with ThreadPoolExecutor(6) as ex:
    for i, r in enumerate(ex.map(one, jobs)): print(i + 1, len(jobs), r, flush=True)
print("DONE", flush=True)
