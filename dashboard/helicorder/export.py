"""Data for the helicorder dashboard (dashboard/helicorder): one week of CC/UW stations at Mount Rainier with the
two-stage model's events (stage 1 QuakeXNet v3 detections + association, stage 2 event-level classifier).

  traces   data/<NET.STA>.txt (the page: the .bin gzipped, base64; artifacts serve no binary files) and data/<NET.STA>.bin, data/<NET.STA>/<YYYY-MM-DD>.bin: Int8, one value per 0.5 s = max |x| of the 1-20 Hz Z trace in the bin,
           compressed as round(127 asinh(v/s) / asinh(A)) (s = the station's noise level over the week, A = DYN);
           -1 = no data. Decode: v/s = sinh(q asinh(A) / 127).
  meta.json  stations (lat, lon, channel, s, days, in the selected network), events (box, labels, stage-1 votes, core
             stations), PNSN events of the week, Wes Thelen's labels (pensive, Rainier).
  Events: HELI_CAT / HELI_RELABEL (default: the 33-station run). For the split catalog (src/stations/split_catalog.py,
  column onset) the box is onset - SPLIT_BOX[0] .. onset + SPLIT_BOX[1] and nc = stations sharing the onset within 12 s:
    HELI_CAT=/data/wsd01/ak287/helicorder_sel/catalog_split HELI_RELABEL=/data/wsd01/ak287/helicorder_sel/relabel ... --events

    ~/miniconda3/envs/surface/bin/python dashboard/helicorder/export.py
"""
import os, io, sys, json, glob, gzip, base64, warnings
import numpy as np, pandas as pd, requests, obspy
import obspy.clients.fdsn
from obspy import UTCDateTime
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/helicorder"
HERE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(HERE, "data")
DAYS = [str((UTCDateTime(2026, 11, 13) + k * 86400).date) for k in range(7)]
BIN, DYN = 0.5, 3000.0
NB = int(86400 / BIN)
SUMMIT = (46.85194, -121.76009)
PRE, POST = 30, 40           # box: first station's detection peak - PRE .. last station's peak + POST (s)
SPLIT_BOX = (10, 60)         # box of a split sub-event: onset - 10 .. onset + 60 s
CAT = os.environ.get("HELI_CAT", f"{W}/catalog"); REL = os.environ.get("HELI_RELABEL", f"{W}/relabel")
REPO = os.path.join(HERE, "..", "..")
WES = os.path.join(REPO, "data", "pensive_labels_20261123.csv")
SEL = os.path.join(REPO, "dashboard", "book", "figures", "stations", "station_table.csv")


def day_trace(ns, chn, day):
    """1-20 Hz Z trace of one station-day, merged with NaN gaps, as (t0, 100 Hz samples) or None."""
    net, sta = ns.split(".")
    t0 = UTCDateTime(day); f = f"{W}/iris_cache/{ns}/{day}.mseed"
    st = obspy.Stream()
    if os.path.exists(f) and os.path.getsize(f):
        st = obspy.read(f).select(channel=chn + "Z")
    if not len(st):
        try:
            st = obspy.clients.fdsn.Client("IRIS").get_waveforms(net, sta, "*", chn + "Z", t0 - 10, t0 + 86410)
        except Exception:
            return None
    st = st.select(location=sorted({t.stats.location for t in st})[0])
    for tr in st:
        if tr.stats.sampling_rate != 100:
            tr.resample(100.0)
    out = np.full(86400 * 100, np.nan, np.float32)
    for tr in st:
        tr.data = tr.data.astype(np.float64); tr.detrend("demean"); tr.taper(0.001, max_length=5)
        tr.filter("bandpass", freqmin=1, freqmax=20, corners=4, zerophase=True)
        i0 = int(round((tr.stats.starttime - t0) * 100)); a, b = max(i0, 0), min(i0 + tr.stats.npts, len(out))
        if b > a:
            out[a:b] = tr.data[a - i0:b - i0]
    return out


def main():
    lists = {d: json.load(open(glob.glob(f"{W}/station_lists/{d.replace('-', '')}_*/stations_*.json")[0])) for d in DAYS}
    sta = {f"{o['net']}.{o['sta']}": o["chn"] for d in DAYS for o in lists[d]}
    inv = obspy.clients.fdsn.Client("IRIS").get_stations(network="CC,UW", station=",".join(s.split(".")[1] for s in sta),
                                                         starttime=UTCDateTime(DAYS[0]), endtime=UTCDateTime(DAYS[-1]) + 86400)
    coord = {f"{n.code}.{s.code}": (s.latitude, s.longitude, s.elevation) for n in inv for s in n}
    if "--events" in sys.argv:                            # stations from the last full run, traces kept
        S = json.load(open(f"{OUT}/stations.json"))
    else:
        S = traces(sta, coord)
        json.dump(S, open(f"{OUT}/stations.json", "w"))
    if "--traces" in sys.argv:
        return
    events(S)


def traces(sta, coord):
    S = []
    for ns, chn in sorted(sta.items()):
        raw = {}
        for d in DAYS:
            x = day_trace(ns, chn, d)
            if x is not None:
                raw[d] = np.nanmax(np.abs(x.reshape(NB, -1)), axis=1)      # all-NaN bins -> NaN
        if not raw:
            print(ns, "no data"); continue
        s = float(np.nanmedian(np.concatenate(list(raw.values()))))
        os.makedirs(f"{OUT}/{ns}", exist_ok=True)
        week = np.full(len(DAYS) * NB, -1, np.int8)
        for d, v in raw.items():
            q = np.where(np.isnan(v), -1, np.clip(np.round(127 * np.arcsinh(v / s) / np.arcsinh(DYN)), 0, 127)).astype(np.int8)
            q.tofile(f"{OUT}/{ns}/{d}.bin"); week[DAYS.index(d) * NB:(DAYS.index(d) + 1) * NB] = q
        week.tofile(f"{OUT}/{ns}.bin")
        open(f"{OUT}/{ns}.txt", "wb").write(base64.b64encode(gzip.compress(week.tobytes(), 9)))   # what the page loads
        la, lo, el = coord[ns]
        S.append(dict(id=ns, chn=chn + "Z", lat=round(la, 5), lon=round(lo, 5), elev=round(el), s=s, days=sorted(raw),
                      d_summit=round(float(np.hypot((lo - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0])), (la - SUMMIT[0]) * 110.57)), 1)))
        print(ns, chn, f"s={s:.3g}", len(raw), "days", flush=True)
    return S


def events(S):

    # events: stage 1 (association) + stage 2 (event-level classifier)
    E = pd.read_csv(f"{CAT}/events.csv"); M = pd.read_csv(f"{CAT}/members.csv.gz")
    L = pd.read_csv(f"{REL}/labels.csv")
    E = E.merge(L[["event_id", "label", "p_eq", "p_px", "p_su", "n_snr10"]].rename(columns={"label": "label2"}), on="event_id", how="left")
    tf = pd.to_datetime(E.t_first, utc=True, format="ISO8601"); tl = pd.to_datetime(E.t_last, utc=True, format="ISO8601")
    split = "onset" in E
    box = list(SPLIT_BOX) if split else [PRE, POST]
    E["a"] = (E.onset if split else tf.astype("int64") / 1e9) - box[0]; E["b"] = (E.onset if split else tl.astype("int64") / 1e9) + box[1]
    mem = {k: [[r.sta, r.cls, round(r.mx, 2), round(r.snr, 1) if np.isfinite(r.snr) else None] for r in g.itertuples()]
           for k, g in M.groupby("event_id")}
    ev = [dict(id=int(r.event_id), a=round(r.a, 1), b=round(r.b, 1), l1=r.label, l2=r.label2 if isinstance(r.label2, str) else None,
               p=[r.p_eq, r.p_px, r.p_su] if isinstance(r.label2, str) else None, n=int(r.n_sta), m=mem.get(r.event_id, []),
               **(dict(nc=int(r.n_sta), par=int(r.parent), sub=int(r.k), nsub=int(r.n_sub)) if split else {}))
          for r in E.itertuples()]
    # PNSN (ComCat, network uw) events of the week within 100 km
    q = requests.get("https://earthquake.usgs.gov/fdsnws/event/1/query", timeout=120, params=dict(
        format="csv", starttime=DAYS[0], endtime=str((UTCDateTime(DAYS[-1]) + 86400).date), latitude=SUMMIT[0], longitude=SUMMIT[1],
        maxradiuskm=100, minmagnitude=-5))
    P = pd.read_csv(io.StringIO(q.text))
    P["d"] = np.hypot((P.longitude - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0])), (P.latitude - SUMMIT[0]) * 110.57)
    pn = [dict(id=r.id, t=round(pd.Timestamp(r.time).timestamp(), 2), type=r.type, mag=r.mag, magType=r.magType, depth=r.depth,
               d=round(r.d, 1), lat=r.latitude, lon=r.longitude, place=r.place) for r in P.itertuples()]
    T = pd.read_csv(SEL); sel = set((T.Network + "." + T.Station)[T.proposal.isin(["core", "add"])])
    for s in S:
        s["sel"] = s["id"] in sel
    wl = pd.read_csv(WES, parse_dates=["Signal Start (UTC)"]); wl = wl[wl.Subnet == "Rainier"]
    wt = wl["Signal Start (UTC)"].dt.tz_localize("UTC").astype("int64") / 1e9
    wes = [dict(t=round(t, 1), l=l, dur=d) for t, l, d in zip(wt, wl.Label, wl.Duration)
           if UTCDateTime(DAYS[0]).timestamp <= t < UTCDateTime(DAYS[-1]).timestamp + 86400]
    meta = dict(days=DAYS, bin=BIN, dyn=DYN, stations=S, events=ev, pnsn=pn, wes=wes, summit=SUMMIT, box=box, split=split,
                made=str(UTCDateTime())[:16])
    json.dump(meta, open(f"{OUT}/meta.json", "w"), separators=(",", ":"))
    print(len(S), "stations,", len(ev), "events,", len(pn), "PNSN,", len(wes), "Wes labels; labels stage 2:", E.label2.value_counts().to_dict())


if __name__ == "__main__":
    main()
