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

CATALOG = os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv")
QXN = ["v13=" + os.path.join(HERE, "..", "..", "models", "quakexnet_v13", "best.pt")]
T_OFF = 25                         # s, catalog_v2 t minus the onset
MARGIN = 200                       # s of the neighbouring days read with each day (events reach tref-130 .. +190)
PNWSTORE_END = 2022


def utc(s):
    from obspy import UTCDateTime
    return UTCDateTime(pd.Timestamp(s).strftime("%Y-%m-%dT%H:%M:%S.%f"))


def day_events(day):
    c = pd.read_csv(CATALOG, usecols=["event_id", "t", "n_sta", "label"])
    t = pd.to_datetime(c.t, utc=True, format="ISO8601") - pd.Timedelta(T_OFF, "s")
    k = t.dt.strftime("%Y-%m-%d") == day
    return pd.DataFrame(dict(id="v2_" + c.event_id[k].astype(str), event_id=c.event_id[k], tref=t[k].astype(str),
                             year=t[k].dt.year, v2_label=c.label[k], v2_n_sta=c.n_sta[k])).reset_index(drop=True)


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
    if d.year <= PNWSTORE_END:
        from pnwstore import WaveformClient
        cl = WaveformClient()
        out = {}
        for x in days:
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
        return out
    from obspy.clients.fdsn import Client
    out = {}
    for x in days:                                    # neighbours only for the margins
        s, e = (x, x + 86400) if x == d else ((d - MARGIN, d) if x < d else (d + 86400, d + 86400 + MARGIN))
        for i in range(3):
            try:
                b = io.BytesIO(); Client("IRIS", timeout=120).get_waveforms(net, sta, "*", "?H?", s, e, filename=b)
                out[str(x.date)] = [b.getvalue()]
                break
            except Exception as ex:
                out[str(x.date)] = []
                if "No data" in str(ex) or "204" in str(ex):
                    break
                time.sleep(10 * (i + 1))
    return out


def window(raw, a, b):
    """The ?H? stream from a to b, one request per day as event_net.fetch_one and pnwstore get_waveforms do."""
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
    return st


def cut_station(args):
    """All events of the day at one station: [(event index, counts, vel, amp)]."""
    ns, day, trefs = args
    t0 = time.time()
    raw = read_station(ns, day)
    t1 = time.time()
    out = []
    if any(raw.values()):
        for i, tr in enumerate(trefs):
            t = utc(tr)
            s = station_arrays(window(raw, t - PRE - 20, t + POST + 20), t)
            if s is not None:
                out.append((i,) + s)
    return ns, out, t1 - t0, time.time() - t1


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
        """Mean over seeds of the stitched (P, E) probabilities, (T, 2, n); clip_stitch(classes=(0, 2)) per trace."""
        torch = self.torch
        T, _, n = X.shape
        starts = self.ws(n, win, stride, 0)
        out = np.zeros((T, 2, n))
        for c0 in range(0, T, chunk):
            x = X[c0:c0 + chunk].astype(np.float64)
            w = np.stack([x[:, :, s:s + win] for s in starts], 1)                  # (t, nw, 3, win)
            w = w - w.mean(-1, keepdims=True)
            w = w / (w.std(-1, keepdims=True) + 1e-10)
            wt = torch.from_numpy(w.reshape(-1, 3, win)).float().to(self.dev)
            acc = np.zeros((len(x), 2, n))
            for m in self.a4:
                with torch.no_grad():
                    p = torch.softmax(m(wt, logits=True), 1)[:, [0, 2]].cpu().numpy().astype(np.float64)
                p = p.reshape(len(x), len(starts), 2, win)
                o = np.zeros((len(x), 2, n))
                for j, s in enumerate(starts):
                    lo = 0 if s == 0 else self.edge
                    hi = win if s + win >= n else win - self.edge
                    o[:, :, s + lo:s + hi] = np.maximum(o[:, :, s + lo:s + hi], p[:, j, :, lo:hi])
                acc += o
            out[c0:c0 + chunk] = acc / len(self.a4)
        return out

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


def run_day(day, out, pool, pk, ms):
    from event_net import qxn_event
    d = os.path.join(out, "days", day)
    if os.path.exists(os.path.join(d, "DONE")):
        return
    os.makedirs(d, exist_ok=True)
    tm = {}
    t = time.time()
    ev = day_events(day)
    ev.to_csv(os.path.join(d, "events.csv"), index=False)
    if not len(ev):
        open(os.path.join(d, "DONE"), "w").write("0 events\n"); return
    cut = pool.map(cut_station, [(ns, day, ev.tref.tolist()) for ns in STATIONS], chunksize=1)
    tm["cut_wall_s"] = time.time() - t
    tm["read_cpu_s"] = sum(c[2] for c in cut); tm["process_cpu_s"] = sum(c[3] for c in cut)
    per = [dict(data=[], vel=[], amp=[], stations=[]) for _ in range(len(ev))]          # wave/<id>.npz, in memory
    for ns, rows, _, _ in cut:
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
        pa = pk.a4_probs(X)
        tm["a4_s"] = time.time() - t; t = time.time()
        pn = pk.phasenet(X, [i[2] for i in ids])
        tm["phasenet_s"] = time.time() - t
        for j, (eid, ns, _) in enumerate(ids):
            r = dict(id=eid, group="v2", station=ns, has_en=bool(np.abs(X[j, 1:]).max() > 0))
            for c, name in enumerate(["a4_P", "a4_E"]):
                r[name], r[name + "_t"] = float(pa[j, c].max()), pa[j, c].argmax() / SR
            for k, v in pn.items():
                r[f"{k}_P"], r[f"{k}_P_t"], r[f"{k}_S"], r[f"{k}_S_t"] = v[j]
            rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(d, "picks.csv"), index=False)
    tm["n_events"] = len(ev)
    json.dump({k: round(v, 1) if isinstance(v, float) else v for k, v in tm.items()}, open(os.path.join(d, "timing.json"), "w"), indent=1)
    open(os.path.join(d, "DONE"), "w").write(f"{len(ev)} events\n")
    print(day, json.dumps({k: round(v, 1) if isinstance(v, float) else v for k, v in tm.items()}), flush=True)


def stream(out, start, end, procs):
    from event_net import load_qxn
    pool = Pool(procs)                                  # before CUDA starts; the workers only read and cut
    pk, ms = Pickers(), load_qxn(QXN)
    for day in pd.date_range(start, end, inclusive="left").strftime("%Y-%m-%d"):
        t = time.time()
        run_day(day, out, pool, pk, ms)
        print(day, f"{time.time() - t:.0f} s", flush=True)


def label(out):
    """Classify every finished day with the fair-evaluation model (qxn+amp+pick, trained on events before 2021)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from event_net import event_feats
    EN = "/data/wsd01/ak287/event_net"
    CL = ["eq", "px", "su"]
    f = event_feats(EN, "v13")
    cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det",
                                                     "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    tr = f[f.split == "train"]; y = tr.cls.map(CL.index)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
    L = []
    for day in sorted(os.listdir(os.path.join(out, "days"))):
        d = os.path.join(out, "days", day)
        if not os.path.exists(os.path.join(d, "DONE")) or not os.path.getsize(os.path.join(d, "qxn.csv")):
            continue
        e = event_feats(d, "v13")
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
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    if a.stage == "stream":
        stream(a.out, a.start, a.end, a.procs)
    else:
        label(a.out)


if __name__ == "__main__":
    main()
