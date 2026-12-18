"""Relabel catalog_v2 with the event-level classifier (QuakeXNet v13 + amplitude + pickers, event_net.py), one day
at a time: every station-day is read once, and every event of that day is cut from it with the same per-event
processing as event_net.fetch_one (event_net.station_arrays), so the features match the training data. QuakeXNet
runs per event (event_net.qxn_event); the pickers run batched over all event-stations of the day and reproduce
pick_summit.pick (a4 clip_stitch, PhaseNet annotate).

  stream (GPU; resumable, one dir per day, skips days with a DONE file):
    PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python \
        src/retrain/relabel_stream.py stream --out /data/wsd01/ak287/relabel --start 2022-06-15 --end 2022-06-16
      days/<date>/events.csv, qxn.csv, picks.csv (event_net formats), timing.json, DONE
  label (surface env, the sklearn of the fair evaluation):
    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/relabel_stream.py label --out /data/wsd01/ak287/relabel
      labels.csv: id, event_id, tref, the old catalog_v2 label, the new label and its class probabilities

pylib holds a waveform-only copy of pnwstore (the seisbench env has no mysql). Event reference time: catalog_v2 `t`
(median detection peak time) runs T_OFF s after the analyst onset (PNSN events: median 25 s, IQR 22-29 s).
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4")
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from event_net import PRE, POST, WIN_PRE, SR, STATIONS, station_arrays

CATALOG = os.environ.get("RELABEL_CATALOG", os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv"))
QXN = ["v13=" + os.path.join(HERE, "..", "..", "models", "quakexnet_v13", "best.pt")]
T_OFF = 25                         # s, catalog_v2 t minus the onset
MARGIN = 200                       # s of the neighbouring days read with each day (events reach tref-130 .. +190)
PNWSTORE_END = 2022


def utc(s):
    from obspy import UTCDateTime
    return UTCDateTime(pd.Timestamp(s).strftime("%Y-%m-%dT%H:%M:%S.%f"))


def catalog_days():
    """{"YYYY-MM-DD": events of that day (by tref)}."""
    c = pd.read_csv(CATALOG, usecols=["event_id", "t", "n_sta", "label"])
    t = pd.to_datetime(c.t, utc=True, format="ISO8601") - pd.Timedelta(T_OFF, "s")
    e = pd.DataFrame(dict(id="v2_" + c.event_id.astype(str), event_id=c.event_id, tref=t.astype(str),
                          year=t.dt.year, v2_label=c.label, v2_n_sta=c.n_sta))
    return {d: g.reset_index(drop=True) for d, g in e.groupby(t.dt.strftime("%Y-%m-%d"))}


IRIS_LOCK = None
IRIS_URL = "https://service.earthscope.org/fdsnws/dataselect/1/query"   # service.iris.edu redirects here, and
                                                                    # requests drops the token on a redirect
STREAM_STATIONS = [s for s in STATIONS if not os.environ.get("RELABEL_STATIONS") or s in os.environ["RELABEL_STATIONS"].split(",")]
                                   # stream only the network stage 2 is fitted on (the label step drops the rest anyway)
IRIS_CACHE = os.environ.get("RELABEL_IRIS_CACHE", "/data/wsd01/ak287/iris_cache")   # full station-days from IRIS, shared with src/locate/extract.py
TOKEN_FILE = os.path.expanduser("~/.earthscope_token")  # optional EarthScope bearer token (1 TiB/day instead of 50 GiB per IP)
_ES = {}


def es_token():
    """EarthScope access token: the SDK's login (`es login`, refreshed here when near expiry), else TOKEN_FILE, else
    None (anonymous, per-IP quota)."""
    try:
        if "c" not in _ES:
            from earthscope_sdk import EarthScopeClient
            _ES["c"] = EarthScopeClient()
        a = _ES["c"].ctx.auth_flow
        a.refresh_if_necessary()
        return a.access_token
    except Exception:
        return open(TOKEN_FILE).read().strip() if os.path.exists(TOKEN_FILE) else None


def iris_get(net, sta, s, e):
    """miniSEED bytes of net.sta ?H? from s to e, b"" when IRIS has none. A 429 (rate or quota: EarthScope's anonymous
    quota is 50 GiB/day per IP) waits out Retry-After and asks again; other failures are retried 6 times and then
    raise, so a day is never finished with a failed download (the old obspy loop gave up after 3 and left the station
    out: 247 days of 2023-24 lost every station)."""
    import requests
    fmt = lambda t: t.strftime("%Y-%m-%dT%H:%M:%S.%f")
    q = dict(net=net, sta=sta, loc="*", cha="?H?", start=fmt(s), end=fmt(e), nodata=404)
    fails, err = 0, None
    while fails < 6:
        h = {"User-Agent": "rainier-relabel (UW ESS)"}
        tok = es_token()
        if tok:
            h["Authorization"] = "Bearer " + tok
        try:
            with IRIS_LOCK:                           # a few requests at a time
                r = requests.get(IRIS_URL, params=q, headers=h, timeout=300)
        except requests.RequestException as ex:
            fails, err = fails + 1, repr(ex); time.sleep(30 * fails); continue
        if r.status_code == 200:
            return r.content
        if r.status_code in (204, 404):
            return b""
        if r.status_code == 429:
            w = int(r.headers.get("Retry-After", 60))
            print(f"IRIS 429 {net}.{sta} {fmt(s)[:10]}: waiting {w} s", flush=True)
            time.sleep(min(w, 3600) + 5)
            continue
        fails, err = fails + 1, f"HTTP {r.status_code}: {r.text[:200]}"
        if r.status_code == 401 and fails > 1:          # refused again with a fresh token: restricted data
            break
        time.sleep(30 * fails)
    raise RuntimeError(f"IRIS {net}.{sta} {fmt(s)} - {fmt(e)}: {err}")


def iris_day(net, sta, x, fetch=True):
    """One full station-day from the cache, downloading it if `fetch`; None if not cached and not fetched."""
    f = os.path.join(IRIS_CACHE, f"{net}.{sta}", f"{x.date}.mseed")
    if os.path.exists(f):
        return open(f, "rb").read()
    if not fetch:
        return None
    b = iris_get(net, sta, x, x + 86400)
    os.makedirs(os.path.dirname(f), exist_ok=True)
    open(f + ".part", "wb").write(b)
    os.replace(f + ".part", f)
    return b


def init_worker(sem):
    global IRIS_LOCK
    IRIS_LOCK = sem


def read_station(ns, day):
    """Raw miniSEED bytes of one station's ?H? channels: {"YYYY-MM-DD": [buffers]} for the day and its neighbours.
    Kept as bytes, not one parsed Stream: parsing a whole day joins records across sub-sample time tears, and the
    accumulated error reaches 0.15 s (15 samples) by mid-day (UW.LO2 2022-01-19). Each event is parsed from the
    bytes with its own start and end time instead, as pnwstore does for a window request, which matches IRIS."""
    import io
    from obspy import UTCDateTime
    net, sta = ns.split(".")
    d = UTCDateTime(day)
    days = [d - 86400, d, d + 86400]
    out = {}
    if d.year <= PNWSTORE_END:
        from pnwstore import WaveformClient
        cl = WaveformClient()
        for x in days:
            if x.year > PNWSTORE_END:                 # Dec 31's margin: pnwstore indexes the next year but has no mount
                continue
            try:
                rows = list(cl._query(["byteoffset", "bytes", "filename"], network=net, station=sta, channel="?H?",
                                      location="*", year=x.year, doy=x.julday))
            except Exception:
                rows = []
            bufs = []
            for off, n, fn in rows:
                with open(cl._filename_mapper(fn), "rb") as f:
                    f.seek(off); bufs.append(f.read(n))
            out[str(x.date)] = bufs
    for x in days:                                    # IRIS: the day itself in full (cached), the neighbours'
        if str(x.date) in out:                        # margins only unless their full day is already cached
            continue
        full = iris_day(net, sta, x, fetch=x == d)
        if full is not None:
            out[str(x.date)] = [full] if full else []
            continue
        s, e = (d - MARGIN, d) if x < d else (d + 86400, d + 86400 + MARGIN)
        b = iris_get(net, sta, s, e)
        out[str(x.date)] = [b] if b else []
    return out


def window(raw, a, b):
    """The ?H? stream from a to b, one request per day as event_net.fetch_one and pnwstore get_waveforms do. After 2022
    the reference is an IRIS request, which keeps only samples inside [a, b]; obspy keeps the nearest sample, up to half
    a sample before a. One sample more shifts the phase of the 50 Hz decimation and moves the amplitude by up to 35%."""
    import io, obspy
    from obspy import UTCDateTime
    st = obspy.Stream()
    day = UTCDateTime(a.date)
    while day < b:
        s, e = max(a, day), min(b, day + 86400 - 0.01)
        for buf in raw.get(str(day.date), []):
            try:
                st += obspy.read(io.BytesIO(buf), starttime=s, endtime=e)
            except Exception:
                try:
                    st += obspy.read(io.BytesIO(buf)).trim(starttime=s, endtime=e)
                except Exception:
                    pass
        day += 86400
    return st.trim(a, b, nearest_sample=False) if a.year > PNWSTORE_END else st


def cut_station(args):
    """All events of the day at one station: [(event index, counts, vel, amp)]."""
    ns, day, trefs = args
    t0 = time.time()
    raw = read_station(ns, day)
    t1 = time.time()
    out, err = [], 0
    if any(raw.values()):
        for i, tr in enumerate(trefs):
            t = utc(tr)
            try:
                s = station_arrays(window(raw, t - PRE - 20, t + POST + 20), t)
            except Exception:                         # broken data: the station is left out of this event
                s, err = None, err + 1
            if s is not None:
                out.append((i,) + s)
    return ns, out, t1 - t0, time.time() - t1, err


class Pickers:
    """pick_summit.pick, batched: a4 (3 seeds, clip_stitch with stride 1500) and PhaseNet stead / volpick (annotate,
    each event-station a separate pseudo-station so seisbench batches them all together)."""

    def __init__(self, dev="cuda"):
        import torch, seisbench.models as sbm
        from surfcat.pick.model import SuSpecPicker
        from surfcat.pick.evaluate import RUNS, EDGE, window_starts
        self.torch, self.dev, self.edge, self.ws = torch, dev, EDGE, window_starts
        self.a4 = [SuSpecPicker.load(os.path.join(RUNS, f"a4_s{s}", "best")).to(dev).eval() for s in range(3)]
        self.pn = {k: sbm.PhaseNet.from_pretrained(k).to(dev).eval() for k in ["stead", "volpick"]}

    def a4_probs(self, X, win=12000, stride=1500, chunk=256):
        """Max and argmax (samples) over time of the mean over seeds of the stitched (P, E) probabilities, each (T, 2);
        clip_stitch(classes=(0, 2)) per trace, all on the GPU in the same precision."""
        torch = self.torch
        T, _, n = X.shape
        starts = self.ws(n, win, stride, 0)
        mx, am = np.zeros((T, 2)), np.zeros((T, 2), int)
        with torch.no_grad():
            for c0 in range(0, T, chunk):
                x = torch.from_numpy(X[c0:c0 + chunk]).to(self.dev, torch.float64)
                w = torch.stack([x[:, :, s:s + win] for s in starts], 1)               # (t, nw, 3, win)
                w = w - w.mean(-1, keepdim=True)
                w = w / (w.std(-1, keepdim=True, unbiased=False) + 1e-10)
                wt = w.reshape(-1, 3, win).float()
                acc = torch.zeros((len(x), 2, n), dtype=torch.float64, device=self.dev)
                for m in self.a4:
                    p = torch.softmax(m(wt, logits=True), 1)[:, [0, 2]].double().reshape(len(x), len(starts), 2, win)
                    o = torch.zeros_like(acc)
                    for j, s in enumerate(starts):
                        lo = 0 if s == 0 else self.edge
                        hi = win if s + win >= n else win - self.edge
                        o[:, :, s + lo:s + hi] = torch.maximum(o[:, :, s + lo:s + hi], p[:, j, :, lo:hi])
                    acc += o
                v, i = (acc / len(self.a4)).max(-1)                                     # first maximum, as np.argmax
                mx[c0:c0 + chunk], am[c0:c0 + chunk] = v.cpu().numpy(), i.cpu().numpy()
        return mx, am

    def phasenet(self, X, t0s):
        """{model: (max P, t P, max S, t S) arrays (T,)}, times in s after each trace's own t0."""
        import obspy
        st = obspy.Stream()
        for i, (x, t0) in enumerate(zip(X, t0s)):
            for k, c in enumerate("ZNE"):
                st.append(obspy.Trace(x[k].astype(np.float64), header=dict(network="XX", station=f"S{i}", channel="HH" + c,
                                                                            sampling_rate=SR, starttime=t0)))
        res = {}
        for k, m in self.pn.items():
            ann = m.annotate(st)
            r = np.full((len(X), 4), np.nan)
            for tr in ann:
                i = int(tr.stats.station[1:]); ph = tr.stats.channel[-1]
                if ph not in "PS":
                    continue
                j = 0 if ph == "P" else 2
                r[i, j] = float(tr.data.max())
                r[i, j + 1] = (tr.stats.starttime - t0s[i]) + tr.data.argmax() / tr.stats.sampling_rate
            res[k] = r
        return res


def run_day(day, ev, cut, out, pk, ms, tm):
    """GPU part of one day; `cut` = cut_station of every station (run ahead in the pool)."""
    from event_net import qxn_event
    d = os.path.join(out, "days", day)
    os.makedirs(d, exist_ok=True)
    ev.to_csv(os.path.join(d, "events.csv"), index=False)
    tm["read_cpu_s"] = sum(c[2] for c in cut); tm["process_cpu_s"] = sum(c[3] for c in cut)
    per = [dict(data=[], vel=[], amp=[], stations=[]) for _ in range(len(ev))]          # wave/<id>.npz, in memory
    tm["cut_errors"] = int(sum(c[4] for c in cut))
    for ns, rows, *_ in cut:
        for i, x, v, a in rows:
            per[i]["data"].append(x); per[i]["vel"].append(v); per[i]["amp"].append(a); per[i]["stations"].append(ns)
    tm["n_event_stations"] = int(sum(len(z["stations"]) for z in per))
    tm["n_stations_with_data"] = int(sum(1 for c in cut if c[1]))

    t = time.time()
    qr = []
    for r, z in zip(ev.itertuples(), per):
        if z["stations"]:
            qr += qxn_event(r.id, dict(vel=np.array(z["vel"]), amp=np.array(z["amp"]), stations=np.array(z["stations"])), ms)
    pd.DataFrame(qr).to_csv(os.path.join(d, "qxn.csv"), index=False)
    tm["qxn_s"] = time.time() - t

    t = time.time()
    ids = [(r.id, ns, utc(r.tref) - WIN_PRE) for r, z in zip(ev.itertuples(), per) for ns in z["stations"]]
    X = np.stack([x for z in per for x in z["data"]]) if ids else np.zeros((0, 3, 1), np.float32)
    rows = []
    if len(X):
        amx, aam = pk.a4_probs(X)
        tm["a4_s"] = time.time() - t; t = time.time()
        pn = pk.phasenet(X, [i[2] for i in ids])
        tm["phasenet_s"] = time.time() - t
        for j, (eid, ns, _) in enumerate(ids):
            r = dict(id=eid, group="v2", station=ns, has_en=bool(np.abs(X[j, 1:]).max() > 0))
            for c, name in enumerate(["a4_P", "a4_E"]):
                r[name], r[name + "_t"] = float(amx[j, c]), aam[j, c] / SR
            for k, v in pn.items():
                r[f"{k}_P"], r[f"{k}_P_t"], r[f"{k}_S"], r[f"{k}_S_t"] = v[j]
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(d, "picks.csv"), index=False)
    tm["n_events"] = len(ev)
    json.dump({k: round(v, 1) if isinstance(v, float) else v for k, v in tm.items()}, open(os.path.join(d, "timing.json"), "w"), indent=1)
    open(os.path.join(d, "DONE"), "w").write(f"{len(ev)} events\n")
    print(day, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in tm.items()}), flush=True)


def stream(out, start, end, procs, ahead=3, iris_conc=6):
    """The pool reads and cuts up to `ahead` days ahead while the GPU works on the current one."""
    from multiprocessing import Semaphore
    from event_net import load_qxn
    pool = Pool(procs, init_worker, (Semaphore(iris_conc),))   # before CUDA starts; the workers only read and cut
    pk, ms = Pickers(), load_qxn(QXN)
    cat = catalog_days()
    days = [d for d in pd.date_range(start, end, inclusive="left").strftime("%Y-%m-%d")
            if not os.path.exists(os.path.join(out, "days", d, "DONE"))]
    empty = pd.DataFrame(columns=next(iter(cat.values())).columns)
    jobs = {}

    def submit(k):
        if k < len(days):
            ev = cat.get(days[k], empty)
            jobs[k] = (ev, time.time(), pool.map_async(cut_station, [(ns, days[k], ev.tref.tolist()) for ns in STREAM_STATIONS],
                                                       chunksize=1) if len(ev) else None)
    for k in range(ahead):
        submit(k)
    for k, day in enumerate(days):
        t = time.time()
        ev, t_sub, job = jobs.pop(k)
        cut = job.get() if job else []
        submit(k + ahead)
        if not len(ev):
            os.makedirs(os.path.join(out, "days", day), exist_ok=True)
            ev.to_csv(os.path.join(out, "days", day, "events.csv"), index=False)
            open(os.path.join(out, "days", day, "DONE"), "w").write("0 events\n")
            continue
        tm = {"cut_wait_s": time.time() - t, "cut_since_submit_s": time.time() - t_sub}
        if not any(c[1] for c in cut):                # no station has data: not finished, retried on the next run
            print(day, "NODATA: no station returned data; left unfinished", flush=True)
            continue
        run_day(day, ev, cut, out, pk, ms, tm)
        print(day, f"{time.time() - t:.0f} s", flush=True)


def label(out):
    """Classify every finished day with the fair-evaluation model (qxn+amp+pick, trained on events before 2021).
    RELABEL_STATIONS (comma-separated NET.STA): build the features, for training and for the catalog, from these
    stations only, so a smaller network is classified by a model fitted on the same network."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from event_net import event_feats
    EN = "/data/wsd01/ak287/event_net"
    CL = ["eq", "px", "su"]
    keep = set(filter(None, os.environ.get("RELABEL_STATIONS", "").split(","))) or None
    f = event_feats(EN, "v13", keep)
    cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det",
                                                     "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    tr = f[f.split == "train"]; y = tr.cls.map(CL.index)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
    L = []
    for day in sorted(os.listdir(os.path.join(out, "days"))):
        d = os.path.join(out, "days", day)
        q = os.path.join(d, "qxn.csv")   # days with no events leave DONE but no qxn.csv
        if not os.path.exists(os.path.join(d, "DONE")) or not os.path.exists(q) or not os.path.getsize(q):
            continue
        e = event_feats(d, "v13", keep)
        p = clf.predict_proba(e[cols])
        L.append(e[["id", "event_id", "tref", "v2_label", "v2_n_sta", "n_sta", "n_snr10"]].assign(
            label=np.array(CL)[p.argmax(1)], **{f"p_{c}": p[:, i].round(4) for i, c in enumerate(CL)}))
    lab = pd.concat(L, ignore_index=True)
    lab.to_csv(os.path.join(out, "labels.csv"), index=False)
    print(len(lab), "events;", pd.crosstab(lab.v2_label, lab.label, margins=True).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["stream", "label"])
    ap.add_argument("--out", default="/data/wsd01/ak287/relabel")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--ahead", type=int, default=3)
    a = ap.parse_args()
    if a.stage == "stream":
        stream(a.out, a.start, a.end, a.procs, a.ahead)
    else:
        label(a.out)


if __name__ == "__main__":
    main()
