# Station lists for the helicorder week, the same way daily_detection_dynamic.fetch_active_stations builds them
# (detection bbox, first usable Z channel alphabetically), restricted to the CC and UW networks.
import json, os, sys
from obspy import UTCDateTime
from obspy.clients.fdsn import Client
import types, re
src = open("/home/ak287/pnw_seismic_event_detection/src/daily_detection_dynamic.py").read()
D = types.SimpleNamespace(**{k: float(v) for k, v in re.findall(r"^(BBOX_\w+)\s*=\s*([-\d.]+)", src, re.M)})
D.EXCLUDE_CHANNEL_PREFIXES = tuple(re.findall(r'"(\w+)",', src.split("EXCLUDE_CHANNEL_PREFIXES = (")[1].split(")")[0]))
print(D)
OUT = "/data/wsd01/ak287/helicorder/station_lists"
c = Client("IRIS")
for k in range(7):
    t0 = UTCDateTime(2026, 11, 13) + k * 86400; t1 = t0 + 86400 - 1
    inv = c.get_stations(network="CC,UW", minlatitude=D.BBOX_MIN_LAT, maxlatitude=D.BBOX_MAX_LAT, minlongitude=D.BBOX_MIN_LON,
                         maxlongitude=D.BBOX_MAX_LON, starttime=t0, endtime=t1, level="channel")
    out = []
    for n in inv:
        for s in n:
            if s.start_date > t1 or (s.end_date and s.end_date < t0) or any(o["sta"] == s.code and o["net"] == n.code for o in out):
                continue
            # seismometers before accelerometers: HH > BH > EH > the rest; strong-motion (EN, HN) never. Alphabetical order
            # picked UW.LON ENZ over HHZ from mid-2019 (detections fell ~20x).
            rank = lambda code: (["HH", "BH", "EH"].index(code[:2]) if code[:2] in ("HH", "BH", "EH") else 3, code)
            chs = [ch.code for ch in sorted(s.channels, key=lambda ch: rank(ch.code)) if ch.code.endswith("Z") and not ch.code.startswith(D.EXCLUDE_CHANNEL_PREFIXES)
                   and ch.code[1] != "N" and (ch.end_date is None or ch.end_date >= t0)]
            if chs:
                c = chs[0][:2]
                if c == "CH" and any(x.startswith("HH") for x in chs):   # CH has metadata but no data at IRIS
                    c = "HH"
                out.append(dict(net=n.code, sta=s.code, chn=c))
    out.sort(key=lambda x: (x["net"], x["sta"]))
    tag = f"{t0.strftime('%Y%m%d_%H%M')}_{t1.strftime('%Y%m%d_%H%M')}"
    os.makedirs(f"{OUT}/{tag}", exist_ok=True)
    json.dump(out, open(f"{OUT}/{tag}/stations_{t0.strftime('%Y%m%d_%H%M')}.json", "w"))
    print(tag, len(out), " ".join(f"{o['net']}.{o['sta']}.{o['chn']}" for o in out))
