"""Transfer test: the per-station QuakeXNet (v13, and the old production v3) on surface events at Cascade volcanoes other
than Mount Rainier. The event GBM (event_net.py) uses Rainier geometry and does not transfer, so the event label here is
the location-free sum_prob rule: per station the most event-like window (event_net.qxn_event, same preprocessing as
production: ground velocity, 50 Hz, windows starting tref-40 .. +20 s every 10 s), then the class probabilities summed
over stations, label = argmax over eq / px / su. The event_net baseline (mean over detecting stations: 1 - p_no >= 0.5
and SNR >= 6 dB) is reported alongside.

Truth
  pnsn  PNSN analyst su / px (data/px_su_2010_to_22_APR_2026.csv; tref = first analyst pick) and eq (USGS ComCat, uw,
        tref = origin + P time to the nearest station), located within EV_KM of a summit (px PX_KM), 2010-2025;
        up to CAP per volcano, class and period (2010-2022 / 2023-2025), drawn evenly over years
  esec  ESEC entries since 2010 away from Rainier (~/surfcat/data/esec_loc/events.csv). The ESEC start time is not the
        seismic onset: tref = the onset of the station-stacked Z 1-20 Hz envelope within -60 .. +120 s of it
Stations: UW / CC / PB with ?H? channels running at the event time, within STA_KM of the event, the MAX_STA nearest;
pnwstore to 2022, EarthScope FDSN after (relabel_stream.iris_get).
Leakage: seen_v13 = the event is in the v13 training set (quakexnet_retrain_vel_summit, onset year <= 2020, train or
val; eq / px by evid, su and ESEC by time); seen_v3 = in the v3 saved train / test id lists (approximate, per trace;
data/label_rules/phase2_training_overlap.py). 2023-2025 is unseen by both.

  ~/miniconda3/envs/surface/bin/python src/retrain/other_volcanoes.py sample --out /data/wsd01/ak287/other_volcanoes
  ~/miniconda3/envs/surface/bin/python src/retrain/other_volcanoes.py fetch --out ... --procs 16   (resumable)
      wave/<id>.npz: vel (S,3,14000) float16 ENZ 50 Hz from tref-110 s, amp (S,), stations, tref, onset_db (ESEC)
  ~/miniconda3/envs/surface/bin/python src/retrain/other_volcanoes.py qxn --out ...                (resumable)
      qxn/<id>.csv: event_net qxn.csv rows for v13 and v3
  ~/miniconda3/envs/surface/bin/python src/retrain/other_volcanoes.py report --out ...
      results.csv (one row per event and model), report.txt
"""
import os, sys, io, re, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4")
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, HERE)
from event_net import PRE, POST, FS, RMS_S, station_arrays

VOLC = {"helens": (46.1912, -122.1944), "baker": (48.7768, -121.8145), "hood": (45.3735, -121.6959),
        "glacier": (48.1125, -121.1139), "adams": (46.2024, -121.4909)}
RAINIER = (46.8528, -121.7604)
EV_KM, PX_KM, STA_KM, MAX_STA, CAP = 15, 20, 25, 12, 300
NETS = "UW,CC,PB"                                       # PNSN permanent networks (the detector's)
PXSU = os.path.join(REPO, "data", "px_su_2010_to_22_APR_2026.csv")
ESEC = os.path.expanduser("~/surfcat/data/esec_loc/events.csv")
TRAIN = "/data/wsd01/ak287/quakexnet_retrain_vel_summit"   # v13 training data (models/quakexnet_v13/config.json)
V3 = "/home/ak287/PNW_Seismic_Event_Classification/"
FDSN = "https://service.earthscope.org/fdsnws/station/1/query"
USGS = "https://earthquake.usgs.gov/fdsnws/event/1/query"
ESEC_LO, ESEC_HI = -60, 120                              # s, ESEC onset search around the listed start
CL = ["eq", "px", "su"]
MODELS = {"v13": os.path.join(REPO, "models", "quakexnet_v13", "best.pt"), "v3": None}   # None: load_model default (v3)


def km(la, lo, la0, lo0):
    return np.hypot((np.asarray(la, float) - la0) * 111.2, (np.asarray(lo, float) - lo0) * 111.2 * np.cos(np.radians(la0)))


def nearest_volcano(la, lo):
    d = {v: km(la, lo, *c) for v, c in VOLC.items()}
    v = min(d, key=lambda k: d[k])
    return v, d[v]


def get_text(url, params, path):
    """Cached FDSN text / csv response."""
    if not os.path.exists(path):
        import requests
        r = requests.get(url, params=params, timeout=600)
        r.raise_for_status()
        open(path + ".part", "w").write(r.text)
        os.replace(path + ".part", path)
    return path


def stations(out):
    """Z channel epochs of UW / CC / PB ?H? stations in the region: ns, lat, lon, start, end."""
    p = get_text(FDSN, dict(net=NETS, cha="?HZ", minlat=44.9, maxlat=49.2, minlon=-123.0, maxlon=-120.5, level="channel",
                            format="text", starttime="2010-01-01"), os.path.join(out, "channels.txt"))
    c = pd.read_csv(p, sep="|")
    c.columns = [x.strip().lstrip("#").strip() for x in c.columns]
    c = c[c.Channel.str[0].isin(list("HEB"))]
    return pd.DataFrame(dict(ns=c.Network + "." + c.Station, lat=c.Latitude, lon=c.Longitude,
                             start=pd.to_datetime(c.StartTime, utc=True, format="ISO8601"),
                             end=pd.to_datetime(c.EndTime.fillna("2100-01-01"), utc=True, format="ISO8601")))


def pick_stations(S, la, lo, t):
    """The MAX_STA nearest stations within STA_KM of (la, lo) with a Z channel running at t: (names, km)."""
    s = S[(S.start <= t) & (S.end > t)].drop_duplicates("ns")
    d = km(s.lat, s.lon, la, lo)
    s = s.assign(d=d)[d <= STA_KM].nsmallest(MAX_STA, "d")
    return s.ns.tolist(), s.d.round(1).tolist()


def strat(g, cap, seed):
    """Up to cap rows, as even over years as possible."""
    if len(g) <= cap:
        return g
    w = 1.0 / g.year.map(g.year.value_counts())
    return g.sample(cap, weights=w, random_state=seed)


def truth_pnsn(out):
    d = pd.read_csv(PXSU)
    d["t0"] = pd.to_datetime(d.orig_time_true, format="mixed", utc=True)
    d["tp"] = d.t0 + pd.to_timedelta(d.traveltime, "s")
    e = d.groupby("evid").agg(cls=("etype", "first"), lat=("lat", "first"), lon=("lon", "first"), depth=("depth", "first"),
                              t0=("t0", "first"), tref=("tp", "min")).reset_index()
    e = e[e.lat != 0]                                   # unlocated (3% of su)
    e["evid"] = "uw" + e.evid.astype(str)
    E = [e]
    for v, (la, lo) in VOLC.items():                    # earthquakes from ComCat (the PNSN list above has su / px only)
        p = get_text(USGS, dict(format="csv", latitude=la, longitude=lo, maxradiuskm=EV_KM, starttime="2010-01-01",
                                endtime="2026-01-01"), os.path.join(out, f"comcat_{v}.csv"))
        c = pd.read_csv(p)
        c = c[c.type == "earthquake"]
        E.append(pd.DataFrame(dict(evid=c.id, cls="eq", lat=c.latitude, lon=c.longitude, depth=c.depth, mag=c.mag,
                                   t0=pd.to_datetime(c.time, utc=True, format="ISO8601"), tref=pd.NaT)))
    e = pd.concat(E, ignore_index=True).drop_duplicates("evid")
    vd = [nearest_volcano(a, b) for a, b in zip(e.lat, e.lon)]
    e["volcano"], e["d_summit"] = [x[0] for x in vd], [x[1] for x in vd]
    e = e[e.d_summit <= np.where(e.cls == "px", PX_KM, EV_KM)]
    e["year"] = e.t0.dt.year
    return e[e.year.between(2010, 2025)].assign(source="pnsn")


def truth_esec():
    E = pd.read_csv(ESEC)
    E["t0"] = pd.to_datetime(E.starttime, format="%Y_%m_%d %H%M%S", utc=True)
    E = E[(E.t0 >= "2010-01-01") & (km(E.latitude, E.longitude, *RAINIER) > 25)].copy()
    keys = {"Helens": "helens", "Hood": "hood", "Baker": "baker", "Adams": "adams", "Glacier Peak": "glacier"}
    def volc(r):
        for k, v in keys.items():
            if k in r["name"]:
                return v
        v, d = nearest_volcano(r.latitude, r.longitude)
        return v if d <= 25 else "other"
    E["volcano"] = E.apply(volc, axis=1)
    return pd.DataFrame(dict(evid="esec" + E.associationId.astype(str), cls="su", lat=E.latitude, lon=E.longitude,
                             depth=0.0, t0=E.t0, tref=E.t0, volcano=E.volcano, year=E.t0.dt.year, source="esec",
                             esec_name=E["name"], esec_type=E["type"],
                             d_summit=[nearest_volcano(a, b)[1] for a, b in zip(E.latitude, E.longitude)]))


def seen_v13(ev):
    """In the v13 training set (train or val: onset year <= 2020)."""
    t = pd.read_csv(os.path.join(TRAIN, "events.csv"), usecols=["event_id", "cls", "onset"])
    t["t"] = pd.to_datetime(t.onset, utc=True, format="ISO8601")
    t = t[t.t.dt.year <= 2020]
    ids = set(t.event_id[t.cls != "su"])
    su_t = np.sort(t.t[t.cls == "su"].astype("int64").to_numpy() / 1e9)
    es = pd.read_csv(os.path.join(TRAIN, "esec.csv"))
    es_t = pd.to_datetime(es.onset, utc=True, format="ISO8601")
    es_t = np.sort(es_t[es_t.dt.year <= 2020].astype("int64").to_numpy() / 1e9)
    def near(ts, x, lo, hi):
        i = np.searchsorted(ts, x + lo)
        return i < len(ts) and ts[i] <= x + hi
    out = []
    for r in ev.itertuples():
        x = pd.Timestamp(r.tref if r.source == "pnsn" and r.cls != "eq" else r.t0).value / 1e9
        if r.source == "esec":
            out.append(near(es_t, x, -120, 300))        # training ESEC onset (picked) vs listed start
        elif r.cls == "su":
            out.append(near(su_t, x, -10, 10))           # PNSN-internal su ids: by time (onset vs first pick)
        else:
            out.append(r.evid in ids)
    return np.array(out)


def seen_v3(ev):
    """In the v3 saved train or test id lists (approximate, per trace; phase2_training_overlap.py); ESEC: unknown."""
    L = lambda f: np.load(f, allow_pickle=True)
    ids = lambda a: {str(x).split("_")[0] for x in a if "_noise_" not in str(x)}
    tr, te = L(V3 + "data/common_train_data_id.npy"), L(V3 + "data/common_test_data_id.npy")
    add = pd.read_csv(V3 + "data/additional_surface_events_good_snr.csv")
    S = ids(tr) | ids(te) | ids(json.load(open(V3 + "data/new_curated_surface_event_ids.json"))) | set(add.event_id.astype(str))
    X = pd.read_csv(V3 + "data/pnw_ml/exotic_metadata.csv", usecols=["event_id", "source_type", "trace_start_time"])
    X = X[(X.source_type == "surface event") & X.event_id.isin(S)]
    xt = np.sort(pd.to_datetime(X.trace_start_time, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
    out = []
    for r in ev.itertuples():
        if r.source == "esec":
            out.append(np.nan)
        elif r.cls == "su":                              # exotic trace start ~ onset - 20..90 s
            x = pd.Timestamp(r.tref).value / 1e9
            i = np.searchsorted(xt, x - 120)
            out.append(float(i < len(xt) and xt[i] <= x + 10))
        else:
            out.append(float(r.evid in S))
    return np.array(out)


def sample(out, seed=0):
    S = stations(out)
    p = truth_pnsn(out)
    p["period"] = np.where(p.year <= 2022, "2010-2022", "2023-2025")
    print("PNSN pool:\n" + p.groupby(["volcano", "cls", "period"]).size().unstack(fill_value=0).to_string(), flush=True)
    p = p.groupby(["volcano", "cls", "period"], group_keys=False).apply(lambda g: strat(g, CAP, seed))
    e = truth_esec()
    e["period"] = np.where(e.year <= 2022, "2010-2022", "2023-2025")
    ev = pd.concat([p, e], ignore_index=True)
    ev["id"] = ev.source + "_" + ev.cls + "_" + ev.evid.astype(str)
    sta = [pick_stations(S, r.lat, r.lon, r.t0) for r in ev.itertuples()]
    ev["sta"] = [";".join(s[0]) for s in sta]
    ev["sta_km"] = [";".join(map(str, s[1])) for s in sta]
    ev["n_sta_avail"] = [len(s[0]) for s in sta]
    # eq: tref = origin + P time (6 km/s) to the nearest station
    eq = ev.tref.isna()
    tt = [np.hypot(s[1][0], max(float(dp) if dp == dp else 5.0, 0)) / 6.0 if s[1] else 0.0 for s, dp in zip(sta, ev.depth)]
    ev.loc[eq, "tref"] = ev.t0[eq] + pd.to_timedelta(np.array(tt)[eq.to_numpy()], "s")
    ev["seen_v13"] = seen_v13(ev)
    ev["seen_v3"] = seen_v3(ev)
    for c in ["t0", "tref"]:
        ev[c] = pd.to_datetime(ev[c], utc=True).astype(str)
    ev = ev[ev.n_sta_avail > 0]
    ev.to_csv(os.path.join(out, "events.csv"), index=False)
    print(ev.groupby(["source", "volcano", "cls"]).agg(n=("id", "size"), seen_v13=("seen_v13", "mean"), seen_v3=("seen_v3", "mean"),
                                                      n_sta=("n_sta_avail", "median")).round(2).to_string(), flush=True)


# ---------------------------------------------------------------- fetch
def init_worker(sem):
    import relabel_stream
    relabel_stream.IRIS_LOCK = sem


def raw_station(ns, a, b):
    """?H? stream of one station from a to b: pnwstore to 2022 (one request per day, as event_net.fetch_one), else (or
    when pnwstore has nothing) EarthScope, trimmed to [a, b] as relabel_stream.window does."""
    import obspy
    from obspy import UTCDateTime
    from relabel_stream import iris_get, PNWSTORE_END
    net, sta = ns.split(".")
    st = obspy.Stream()
    if a.year <= PNWSTORE_END:
        from pnwstore import WaveformClient
        cl = WaveformClient()
        day = UTCDateTime(a.date)
        while day < b:
            try:
                st += cl.get_waveforms(network=net, station=sta, channel="?H?", location="*",
                                       starttime=max(a, day), endtime=min(b, day + 86400 - 0.01))
            except Exception:
                pass
            day += 86400
    if not len(st):
        try:
            buf = iris_get(net, sta, a, b)
            if buf:
                st = obspy.read(io.BytesIO(buf)).trim(a, b, nearest_sample=False)
        except Exception as ex:
            print("IRIS failed", ns, a, repr(ex)[:100], flush=True)
            raise
    return st


def esec_onset(vel, amp):
    """Onset (s after the reference) and peak (dB) of the station-mean Z 1-20 Hz 2 s RMS over each station's 10th
    percentile: the first time in ESEC_LO .. the peak where it reaches half the peak dB."""
    import scipy.signal as ss
    from scipy.ndimage import uniform_filter1d
    sos = ss.butter(4, [1, 20], "bandpass", fs=FS, output="sos")
    ok = np.abs(vel[:, 2].astype(np.float32)).max(1) > 0
    if not ok.any():
        return 0.0, np.nan
    e2 = ss.sosfiltfilt(sos, vel[ok, 2].astype(np.float64) * amp[ok, None], axis=-1) ** 2
    rms = np.sqrt(np.maximum(uniform_filter1d(e2, RMS_S * FS, axis=-1), 0))
    db = 20 * np.log10(rms / (np.percentile(rms, 10, axis=1)[:, None] + 1e-30) + 1e-30)
    D = db.mean(0)
    lo, hi = (PRE + ESEC_LO) * FS, (PRE + ESEC_HI) * FS
    k = lo + int(np.argmax(D[lo:hi]))
    j = lo + int(np.argmax(D[lo:k + 1] >= 0.5 * D[k]))
    return j / FS - PRE, float(D[k])


def fetch_one(r, out):
    p = os.path.join(out, "wave", f"{r['id']}.npz")
    if os.path.exists(p):
        return "skip"
    from relabel_stream import utc
    t = utc(r["tref"])
    pad = (-ESEC_LO, ESEC_HI) if r["source"] == "esec" else (0, 0)
    a, b = t - PRE - 20 - pad[0], t + POST + 20 + pad[1]
    raw = {}
    for ns in str(r["sta"]).split(";"):
        raw[ns] = raw_station(ns, a, b)                  # raises after IRIS retries: the event is left for the next run
    onset_s, onset_db = 0.0, np.nan
    def arrays(t):
        vel, amp, stas = [], [], []
        for ns, st in raw.items():
            s = station_arrays(st.copy(), t) if len(st) else None
            if s is not None:
                vel.append(s[1]); amp.append(s[2]); stas.append(ns)
        return vel, amp, stas
    vel, amp, stas = arrays(t)
    if r["source"] == "esec" and stas:                  # the ESEC start is not the onset: find it, cut again
        onset_s, onset_db = esec_onset(np.array(vel), np.array(amp))
        t = t + onset_s
        vel, amp, stas = arrays(t)
    np.savez_compressed(p + ".tmp.npz", vel=np.array(vel, np.float16).reshape(len(vel), 3, (PRE + POST) * FS), amp=np.array(amp),
                        stations=np.array(stas), tref=str(t), onset_s=onset_s, onset_db=onset_db)
    os.replace(p + ".tmp.npz", p)
    return len(stas)


def _fetch(args):
    try:
        return fetch_one(*args)
    except Exception as ex:
        return "error " + repr(ex)[:120]


def fetch(out, procs):
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    todo = [r for r in ev.to_dict("records") if not os.path.exists(os.path.join(out, "wave", f"{r['id']}.npz"))]
    todo.sort(key=lambda r: r["tref"] < "2023")         # IRIS-bound (2023+) first, they are the slow ones
    print(len(ev), "events,", len(todo), "to fetch", flush=True)
    err = 0
    with Pool(procs, init_worker, (Semaphore(6),)) as pool:
        for i, s in enumerate(pool.imap_unordered(_fetch, [(r, out) for r in todo], chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 50 == 0:
                print(f"fetched {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


# ---------------------------------------------------------------- QuakeXNet
def models(dev="cuda"):
    import torch
    sys.path.insert(0, os.path.join(HERE, ".."))
    from train import Prep
    from load_model import load_quakexnet
    ms = {}
    for k, p in MODELS.items():
        m = load_quakexnet(device=dev)
        if p:
            m.load_state_dict(torch.load(p, map_location=dev))
        ms[k] = (m.eval(), Prep(m, dev))
    return ms


def qxn(out):
    from event_net import qxn_event
    ms = models()
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    os.makedirs(os.path.join(out, "qxn"), exist_ok=True)
    n = 0
    for r in ev.itertuples():
        w, q = os.path.join(out, "wave", f"{r.id}.npz"), os.path.join(out, "qxn", f"{r.id}.csv")
        if not os.path.exists(w) or os.path.exists(q):
            continue
        z = np.load(w)
        rows = qxn_event(r.id, z, ms) if len(z["stations"]) else []
        pd.DataFrame(rows, columns=["id", "station", "model", "amp", "snr_db", "p_eq", "p_px", "p_no", "p_su"]).to_csv(q, index=False)
        n += 1
        if n % 200 == 0:
            print("qxn", n, flush=True)
    print("QXN_DONE", n, "new events", flush=True)


# ---------------------------------------------------------------- report
def event_labels(q):
    """Per event and model: sum_prob (all stations) and det_mean (event_net baseline) labels."""
    q = q.assign(det=((1 - q.p_no) >= 0.5) & (q.snr_db >= 6))
    rows = []
    for (i, m), x in q.groupby(["id", "model"]):
        s = x[["p_eq", "p_px", "p_su"]].sum().to_numpy()
        d = x[x.det][["p_eq", "p_px", "p_su"]]
        r = dict(id=i, model=m, n_sta=len(x), n_det=len(d), n_snr10=int((x.snr_db >= 10).sum()),
                 pred=CL[int(s.argmax())], **{f"sum_{c}": round(float(v), 3) for c, v in zip(CL, s)}, sum_no=round(float(x.p_no.sum()), 3),
                 pred_det=CL[int(d.mean().to_numpy().argmax())] if len(d) else "none")
        top = np.sort(s)[::-1]
        r["score"] = round(float((top[0] - top[1]) / np.sqrt(len(x))), 3)   # margin / sqrt(n_sta), < 0.8 = uncertain
        rows.append(r)
    return pd.DataFrame(rows)


def metrics(g, pred="pred"):
    """Confusion (truth rows) + su / px recall and precision on one subset."""
    cm = pd.crosstab(g.cls, g[pred]).reindex(index=[c for c in CL if (g.cls == c).any()],
                                             columns=CL + (["none"] if (g[pred] == "none").any() else []), fill_value=0)
    m = {}
    for c in ["su", "px", "eq"]:
        t, p_ = g.cls == c, g[pred] == c
        m[f"{c}_rec"] = f"{(t & p_).sum()}/{t.sum()}={(t & p_).sum() / t.sum():.2f}" if t.any() else "-"
        m[f"{c}_prec"] = f"{(t & p_).sum()}/{p_.sum()}={(t & p_).sum() / p_.sum():.2f}" if p_.any() else "-"
    return cm, m


def rainier_ref():
    """Rainier, the same sum_prob rule on existing event_net v13 rows (PNSN 2021-2022 test events; no rerun)."""
    EN = "/data/wsd01/ak287/event_net"
    ev = pd.read_csv(os.path.join(EN, "events.csv"))
    A = ev[(ev.split == "test") & (ev.source == "pnsn")]
    q = pd.read_csv(os.path.join(EN, "qxn.csv")).query("model == 'v13'")
    l = event_labels(q[q.id.isin(A.id)]).merge(A[["id", "cls"]], on="id")
    cm, m = metrics(l)
    return cm, m


def freq_index(z):
    """Frequency index of the loudest station (Z, tref-5 .. +30 s): log10 of mean |spectrum| 10-20 Hz over 1-5 Hz."""
    v = z["vel"][:, 2].astype(np.float64) * z["amp"][:, None]
    if not len(v):
        return np.nan
    w = v[:, (PRE - 5) * FS:(PRE + 30) * FS]
    x = w[np.argmax((w ** 2).mean(1))]
    X = np.abs(np.fft.rfft((x - x.mean()) * np.hanning(len(x))))
    f = np.fft.rfftfreq(len(x), 1 / FS)
    return float(np.log10(X[(f >= 10) & (f <= 20)].mean() / (X[(f >= 1) & (f <= 5)].mean() + 1e-30) + 1e-30))


def report(out):
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    fs = [os.path.join(out, "qxn", f"{i}.csv") for i in ev.id]
    have = [f for f in fs if os.path.exists(f) and os.path.getsize(f) > 60]
    q = pd.concat([pd.read_csv(f) for f in have], ignore_index=True)
    lab = event_labels(q)
    meta = {}
    for i in ev.id:
        w = os.path.join(out, "wave", f"{i}.npz")
        if os.path.exists(w):
            z = np.load(w)
            meta[i] = dict(tref_used=str(z["tref"]), onset_s=float(z["onset_s"]), onset_db=float(z["onset_db"]), fi=freq_index(z))
    M = pd.DataFrame.from_dict(meta, orient="index").rename_axis("id").reset_index()
    R = ev.merge(M, on="id", how="left").merge(lab, on="id", how="left")
    s = np.where(R.model == "v13", R.seen_v13.astype(float), R.seen_v3.astype(float))
    R["seen"] = np.select([s == 1, s == 0], ["seen", "unseen"], "unknown")
    cols = ["id", "model", "volcano", "source", "cls", "pred", "pred_det", "sum_eq", "sum_px", "sum_su", "sum_no", "score",
            "n_sta", "n_det", "n_snr10", "n_sta_avail", "fi", "seen", "seen_v13", "seen_v3", "year", "period", "t0", "tref_used",
            "onset_s", "onset_db", "lat", "lon", "depth", "d_summit", "evid", "esec_name", "esec_type", "sta", "sta_km"]
    R[cols].to_csv(os.path.join(out, "results.csv"), index=False)

    L = [f"QuakeXNet transfer to other Cascade volcanoes; {len(ev)} events sampled, {ev.id.isin(M.id).sum()} fetched, "
         f"{R.model.notna().groupby(R.id).any().sum()} with >= 1 station of data.",
         "Event label: sum_prob = argmax of per-station probabilities summed over stations (most event-like window per station). "
         "det_mean = event_net baseline (mean over stations with 1-p_no >= 0.5 and SNR >= 6 dB; 'none' if no station detects).",
         "Precision depends on the sampled class mix (up to 300 per volcano / class / period); recall does not.",
         f"Stations: UW/CC/PB within {STA_KM} km of the event, up to {MAX_STA}.  Events: su/eq within {EV_KM} km of the summit, px within {PX_KM} km."]
    nodata = ev[~ev.id.isin(R.id[R.model.notna()])]
    L.append(f"\nno station data: {len(nodata)} events " + str(nodata.groupby(["volcano", "cls"]).size().to_dict()))
    P = R[R.source == "pnsn"]

    def block(title, g, pred="pred"):
        cm, m = metrics(g, pred)
        L.append(f"\n-- {title} (n={len(g)})\n" + cm.to_string() + "\n   " + "  ".join(f"{k} {v}" for k, v in m.items()))

    for model in ["v13", "v3"]:
        Pm = P[P.model == model]
        if Pm.empty:
            continue
        L.append(f"\n\n================ {model}: PNSN analyst labels ================")
        block(f"{model} ALL volcanoes, sum_prob", Pm)
        block(f"{model} ALL volcanoes, det_mean", Pm, "pred_det")
        for v in VOLC:
            g = Pm[Pm.volcano == v]
            if len(g):
                block(f"{model} {v}, sum_prob", g)
        L.append(f"\n---- {model}: by training exposure (seen = in {model} training)")
        for s in ["seen", "unseen"]:
            g = Pm[Pm.seen == s]
            if len(g):
                block(f"{model} ALL {s}", g)
                for v in VOLC:
                    gv = g[g.volcano == v]
                    if len(gv) >= 20:
                        block(f"{model} {v} {s}", gv)
        L.append(f"\n---- {model}: clean test 2023-2025 (after both models' training data)")
        g = Pm[Pm.period == "2023-2025"]
        block(f"{model} ALL 2023-2025", g)
        for v in VOLC:
            gv = g[g.volcano == v]
            if len(gv):
                block(f"{model} {v} 2023-2025", gv)
        L.append(f"\n---- {model}: su recall / su->px / su->eq by station count (sum_prob)")
        s = Pm[Pm.cls == "su"]
        L.append(s.groupby(["volcano", pd.cut(s.n_sta, [0, 2, 5, 8, 99], labels=["1-2", "3-5", "6-8", "9+"])], observed=True)
                 .apply(lambda x: pd.Series(dict(n=len(x), su=(x.pred == "su").mean(), px=(x.pred == "px").mean(), eq=(x.pred == "eq").mean())),
                        include_groups=False).round(2).to_string())
        L.append(f"\n---- {model}: share flagged uncertain (score < 0.8) and accuracy of the rest")
        L.append(Pm.groupby(["volcano", "cls"]).apply(lambda x: pd.Series(dict(n=len(x), flagged=(x.score < 0.8).mean(),
                 acc_unflagged=(x.pred[x.score >= 0.8] == x.name[1]).mean())), include_groups=False).round(2).to_string())

    L.append("\n\n================ frequency index (loudest station, Z, tref-5..+30 s; log10 |X| 10-20 Hz / 1-5 Hz) ================")
    g = P[P.model == "v13"]
    L.append("median FI, PNSN events, by volcano and analyst class (v13 prediction share in brackets):")
    L.append(g.groupby(["volcano", "cls"]).apply(lambda x: pd.Series(dict(n=len(x), fi=x.fi.median(), **{f"pred_{c}": (x.pred == c).mean() for c in CL})),
                                                 include_groups=False).round(2).to_string())
    s = g[g.cls == "su"]
    L.append("\nPNSN su by v13 prediction (median FI):\n" + s.groupby(["volcano", "pred"]).fi.agg(["size", "median"]).round(2).to_string())
    try:
        EN = "/data/wsd01/ak287/event_net"
        A = pd.read_csv(os.path.join(EN, "events.csv")).query("split == 'test' and source == 'pnsn'")
        fr = A.assign(fi=[freq_index(np.load(os.path.join(EN, "wave", f"{i}.npz"))) if os.path.exists(os.path.join(EN, "wave", f"{i}.npz")) else np.nan for i in A.id])
        L.append("\nRainier PNSN 2021-22 (event_net waves), median FI by class: " + fr.groupby("cls").fi.median().round(2).to_dict().__repr__())
    except Exception as ex:
        L.append("rainier FI failed: " + repr(ex))

    E = R[R.source == "esec"].pivot_table(index=["id", "volcano", "esec_name", "esec_type", "t0", "onset_s", "onset_db", "seen_v13"],
                                          columns="model", values=["pred", "n_sta"], aggfunc="first")
    if len(E):
        E.columns = [f"{a}_{b}" for a, b in E.columns]
        E = E.reset_index().sort_values(["volcano", "t0"])
        E["t0"] = E.t0.str[:19]
        L.append("\n\n================ ESEC surface events (truth su) ================")
        L.append("onset_s: picked onset relative to the ESEC start; onset_db: station-mean envelope peak over background")
        for model in ["v13", "v3"]:
            if f"pred_{model}" in E:
                L.append(f"{model}: su {(E[f'pred_{model}'] == 'su').sum()}/{E[f'pred_{model}'].notna().sum()}, "
                         f"by volcano " + str(E.groupby("volcano")[f"pred_{model}"].apply(lambda s: f"{(s == 'su').sum()}/{s.notna().sum()}").to_dict()))
        L.append(E.to_string(index=False, float_format=lambda x: f"{x:.1f}"))

    L.append("\n\n================ Rainier reference (existing results, quoted) ================")
    L.append("event_net fair_v13.txt, PNSN 2021-22 (428 eq / 72 px / 248 su), baseline mean qxn prob (no learning): macro F1 0.861, "
             "su->su 0.863, su->px 0.121, px->px 0.972, eq->eq 0.904; production GBM (qxn+amp+pick): F1 0.946, su->su 0.980, px->px 0.958")
    L.append("bench eval_report.txt, gold PNSN traces (trace level, single station): su->su v3 0.807 / v13 0.923; su->px v3 0.170 / v13 0.059; "
             "px->px v3 0.949 / v13 0.885; eq->eq v3 0.883 / v13 0.896")
    try:
        cm, m = rainier_ref()
        L.append("same sum_prob rule on event_net qxn.csv rows (v13, PNSN 2021-22, Rainier stations <= 22 km of the summit):\n"
                 + cm.to_string() + "\n   " + "  ".join(f"{k} {v}" for k, v in m.items()))
    except Exception as ex:
        L.append("rainier sum_prob reference failed: " + repr(ex))
    open(os.path.join(out, "report.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "fetch", "qxn", "report"])
    ap.add_argument("--out", default="/data/wsd01/ak287/other_volcanoes")
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "wave"), exist_ok=True)
    {"sample": lambda: sample(a.out), "fetch": lambda: fetch(a.out, a.procs), "qxn": lambda: qxn(a.out),
     "report": lambda: report(a.out)}[a.stage]()


if __name__ == "__main__":
    main()
