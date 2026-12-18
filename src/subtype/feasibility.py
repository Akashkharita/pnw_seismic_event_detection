"""Can surface events be told apart by type (rockfall, ice fall, snow avalanche, debris flow, icequake)? Feasibility test.

Before building a sub-classifier for the 1.07 million su in the catalog: do the waveform physics (and the context: season,
hour of day) separate the events whose type is known, and does what is learned at one volcano hold at another?

Reference events (known type), Pacific Northwest volcanoes, 2001-2025:
  rockfall      ESEC rock falls, rock / rock-and-ice avalanches and slides (incl. Nisqually 2011), flow-log rock falls
  ice fall      ESEC ice falls and ice avalanches, flow-log ice falls
  snow aval.    ESEC snow avalanches, flow-log avalanches (Rainier, St Helens)
  debris flow   ESEC debris flows, lahars, outburst floods, flow-log debris flows
  icequake      PNSN REDPy repeating families at Rainier (2019-2025; repeating stick-slip icequakes, Allstadt & Malone
                2014), at most PER_FAMILY per family
  summit LF     events PNSN located as earthquakes within 2 km of the Rainier summit that our catalog calls su (low-
                frequency summit events with P and S, see memory summit-lf-earthquakes)
ESEC and flow-log entries of the same event (same volcano, starts within DEDUP_S s) are kept once, with the ESEC type.
Mixed ESEC types ("ice fall, snow avalanche", "ice and snow avalanche") and non-volcano ESEC events are left out.

Steps
  refs      -> W/refs.csv and data/subtype/refs_summary.txt
  fetch     vertical waveforms at the MAX_STA nearest stations within STA_KM (UW, CC, PB; pnwstore to 2022, then
            EarthScope), from PRE_S before the start to POST_S after the end (window capped at MAX_WIN_S) -> W/wave/<id>.npz
  features  su_features.extract_features per station (envelope, spectral and time-frequency features, 1-20 Hz),
            median over stations; context: month and local hour (as circles) -> W/features.csv
  fetch_long  the same stations on one window for every event, LONG_PRE before to LONG_POST after the start, so no
            feature can learn the window length (the analyst end times differ by source) -> W/wave_long/<id>.npz
  fetch_multi  the same 12-minute window at up to MULTI_STA stations within MULTI_KM -> W/wave_multi/<id>.npz
  features_multi  multi-station features (multi_features below) -> W/features_multi.csv
  features_long  long-event features (long_features below) per station, median over stations -> W/features_long.csv
  test      random forests (balanced classes): repeated stratified 5-fold and leave-one-volcano-out, with physics only,
            context only and both; confusion matrices, per-class recall, feature importance -> data/subtype/feasibility.txt

  ~/miniconda3/envs/surface/bin/python src/subtype/feasibility.py refs|fetch|features|test
"""
import os, sys, io, json, glob, argparse
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
sys.path.insert(0, os.path.join(HERE, "..", "precursors")); sys.path.insert(0, os.path.join(HERE, "..", "helens"))
W = "/data/wsd01/ak287/subtype"
OUT = os.path.join(REPO, "data", "subtype")
ESEC = os.path.join(W, "esec_v4", "Events.csv")           # ScienceBase 10.5066/P90VGCSK ver. 4.0 (Oct 2026)
FDSN = "https://service.earthscope.org/fdsnws/station/1/query"
VOLC = {"Rainier": (46.8528, -121.7604), "Helens": (46.1912, -122.1944), "Hood": (45.3735, -121.6959),
        "Baker": (48.7768, -121.8145), "Adams": (46.2024, -121.4909), "Glacier Peak": (48.1125, -121.1139)}
NETS = "UW,CC,PB"
MAX_STA, STA_KM = 3, 20.0
PRE_S, POST_S, MAX_WIN_S, MIN_EVENT_S = 60.0, 60.0, 900.0, 90.0
DEDUP_S = 600
LONG_PRE, LONG_POST = 120.0, 600.0
MULTI_STA, MULTI_KM = 8, 25.0                     # stations for the multi-station features (fetch_multi)
PER_FAMILY, N_ICEQUAKE = 2, 300
CLASSES = ["rockfall", "ice fall", "snow avalanche", "debris flow", "icequake", "summit LF"]
TYPE_MAP = {"rock fall": "rockfall", "rock and ice fall": "rockfall", "rock fall, debris avalanche": "rockfall",
            "rock and ice avalanche": "rockfall", "rock fall, rock and ice avalanche": "rockfall", "rock slide": "rockfall",
            "rock slide-debris avalanche": "rockfall", "debris avalanche": "rockfall",
            "ice fall": "ice fall", "ice avalanche": "ice fall", "ice and debris avalanche": "ice fall",
            "snow avalanche": "snow avalanche", "snow avalanche, wet slide": "snow avalanche",
            "snow avalanche, wet snow slide": "snow avalanche",
            "debris flow": "debris flow", "outburst flood, debris flow": "debris flow", "debris slide, debris flow": "debris flow"}
FLOWLOG = {"rock fall": "rockfall", "ice fall": "ice fall", "avalanche": "snow avalanche", "debris flow": "debris flow",
           "debris flow / lahar": "debris flow"}
RNG = np.random.default_rng(7)


def km(la, lo, la0, lo0):
    return np.hypot((np.asarray(la, float) - la0) * 111.2, (np.asarray(lo, float) - lo0) * 111.2 * np.cos(np.radians(la0)))


# ---------------------------------------------------------------- reference events
def refs():
    os.makedirs(W, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    R = []
    E = pd.read_csv(ESEC, encoding="utf-8-sig")
    for c in ["Latitude", "Longitude"]:
        E[c] = pd.to_numeric(E[c], errors="coerce")
    E["t0"] = pd.to_datetime(E.StartTime, errors="coerce", utc=True, format="mixed")
    E["t1"] = pd.to_datetime(E.EndTime, errors="coerce", utc=True, format="mixed")
    E = E[(E.t0 >= "2001-01-01") & E.Type.isin(TYPE_MAP)]
    for _, r in E.iterrows():
        d = {v: km(r.Latitude, r.Longitude, *c) for v, c in VOLC.items()}
        v = min(d, key=d.get)
        if d[v] > 25:
            continue
        R.append(dict(id=f"esec{r.Eid}", cls=TYPE_MAP[r.Type], volcano=v, lat=r.Latitude, lon=r.Longitude, t0=r.t0,
                      t1=r.t1 if pd.notna(r.t1) else r.t0 + pd.Timedelta(seconds=MIN_EVENT_S), source="ESEC", note=f"{r.Name}; {r.Type}"))
    import precursors, helens
    for f, v, kind in [(os.path.join(REPO, "data", "precursors", "rainier_flow_log.csv"), "Rainier", precursors.kind),
                       (os.path.join(REPO, "data", "helens", "helens_flow_log.csv"), "Helens", helens.kind)]:
        L = pd.read_csv(f)
        for i, r in L.iterrows():
            k = FLOWLOG.get(kind(str(r.remarks)))
            t0 = pd.to_datetime(r.t_start, utc=True, errors="coerce")
            if k is None or pd.isna(t0) or t0 < pd.Timestamp("2001-01-01", tz="UTC"):
                continue
            t1 = pd.to_datetime(r.t_end, utc=True, errors="coerce")
            R.append(dict(id=f"log{v[0]}{i}", cls=k, volcano=v, lat=VOLC[v][0], lon=VOLC[v][1], t0=t0,
                          t1=t1 if pd.notna(t1) else t0 + pd.Timedelta(seconds=MIN_EVENT_S), source="flow log", note=str(r.remarks)[:120]))
    R = pd.DataFrame(R).sort_values("t0").reset_index(drop=True)
    keep = np.ones(len(R), bool)                                       # ESEC wins over a flow-log copy of the same event
    for i, r in R[R.source == "flow log"].iterrows():
        e = R[(R.source == "ESEC") & (R.volcano == r.volcano) & ((R.t0 - r.t0).abs().dt.total_seconds() <= DEDUP_S)]
        if len(e):
            keep[i] = False
    R = R[keep]
    # icequakes: PNSN REDPy repeating families at Rainier
    q = pd.read_csv(os.path.join(REPO, "data", "redpy_rainier", "catalog_pnsn_2026-11-04.txt"), sep="\t")
    q.columns = ["family", "t"]
    q["t"] = pd.to_datetime(q.t, utc=True, format="ISO8601")
    q = q.groupby("family", group_keys=False).apply(lambda g: g.sample(min(len(g), PER_FAMILY), random_state=0))
    q = q.sample(min(len(q), N_ICEQUAKE), random_state=0)
    R = pd.concat([R, pd.DataFrame(dict(id="redpy" + q.family.astype(str) + "_" + q.t.dt.strftime("%Y%m%d%H%M%S"), cls="icequake",
                                        volcano="Rainier", lat=VOLC["Rainier"][0], lon=VOLC["Rainier"][1], t0=q.t,
                                        t1=q.t + pd.Timedelta(seconds=MIN_EVENT_S), source="REDPy", note="family " + q.family.astype(str)))])
    # summit LF: PNSN earthquakes within 2 km of the summit that our catalog calls su
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "label", "pnsn_type", "pnsn_evid", "d_summit_km", "lat", "lon"])
    c = C[(C.pnsn_type == "eq") & (C.label == "su") & (C.d_summit_km <= 2)]
    t = pd.to_datetime(c.t_onset, utc=True)
    R = pd.concat([R, pd.DataFrame(dict(id="lf" + c.id.str.replace("v2_", ""), cls="summit LF", volcano="Rainier", lat=c.lat, lon=c.lon,
                                        t0=t, t1=t + pd.Timedelta(seconds=MIN_EVENT_S), source="PNSN eq at summit", note="PNSN " + c.pnsn_evid.astype(str)))])
    R["t1"] = np.maximum(R.t1, R.t0 + pd.Timedelta(seconds=MIN_EVENT_S))
    R.to_csv(os.path.join(W, "refs.csv"), index=False)
    s = pd.crosstab(R.cls, R.volcano, margins=True)
    txt = f"reference events by type and volcano (2001-2025)\n{s.to_string()}\n\nby source\n{pd.crosstab(R.cls, R.source).to_string()}\n"
    open(os.path.join(OUT, "refs_summary.txt"), "w").write(txt)
    print(txt)


# ---------------------------------------------------------------- waveforms
def stations():
    p = os.path.join(W, "channels.txt")
    if not os.path.exists(p):
        import requests
        r = requests.get(FDSN, params=dict(net=NETS, cha="?HZ", minlat=44.9, maxlat=49.2, minlon=-123.0, maxlon=-120.5,
                                           level="channel", format="text", starttime="2001-01-01"), timeout=600)
        r.raise_for_status()
        open(p, "w").write(r.text)
    c = pd.read_csv(p, sep="|")
    c.columns = [x.strip().lstrip("#").strip() for x in c.columns]
    c = c[c.Channel.str[0].isin(list("HEB"))]
    return pd.DataFrame(dict(ns=c.Network + "." + c.Station, cha=c.Channel, lat=c.Latitude, lon=c.Longitude,
                             scale=np.where(c.ScaleUnits.astype(str).str.upper().str.strip() == "M/S", c.Scale, np.nan),
                             start=pd.to_datetime(c.StartTime, utc=True, format="ISO8601"),
                             end=pd.to_datetime(c.EndTime.fillna("2100-01-01"), utc=True, format="ISO8601")))


def init_worker(sem):
    import relabel_stream
    relabel_stream.IRIS_LOCK = sem


def fetch_one(r, S, sub="wave"):
    p = os.path.join(W, sub, f"{r['id']}.npz")
    if os.path.exists(p):
        return "skip"
    from obspy import UTCDateTime
    from other_volcanoes import raw_station
    t0, t1 = pd.Timestamp(r["t0"]), pd.Timestamp(r["t1"])
    s = S[(S.start <= t0) & (S.end > t0)].copy()
    s["d"] = km(s.lat, s.lon, r["lat"], r["lon"])
    nmax, rkm = (MULTI_STA, MULTI_KM) if sub.endswith("multi") else (MAX_STA, STA_KM)
    s = s[s.d <= rkm].sort_values("d").drop_duplicates("ns").head(nmax)
    if sub == "wave_long" or sub.endswith("multi"):
        a, b = UTCDateTime(t0.to_pydatetime()) - LONG_PRE, UTCDateTime(t0.to_pydatetime()) + LONG_POST
    else:
        a = UTCDateTime(t0.to_pydatetime()) - PRE_S
        b = min(UTCDateTime(t1.to_pydatetime()) + POST_S, a + MAX_WIN_S)
    data, names, fs, dist, cha, scale, lat, lon = [], [], [], [], [], [], [], []
    for ns, d, la, lo in zip(s.ns, s.d, s.lat, s.lon):
        try:
            st = raw_station(ns, a, b).select(component="Z")
        except RuntimeError as ex:                   # restricted data (CC.PANH 2018): drop the station, not the event
            if "HTTP 401" in str(ex):
                continue
            raise
        if not len(st):
            continue
        st.merge(fill_value=0)
        tr = max(st, key=lambda x: x.stats.npts)
        if tr.stats.npts < 0.8 * (b - a) * tr.stats.sampling_rate:
            continue
        data.append(tr.data.astype(np.float32)); names.append(ns); fs.append(tr.stats.sampling_rate); dist.append(d)
        sc = S[(S.ns == ns) & (S.cha == tr.stats.channel) & (S.start <= t0) & (S.end > t0)].scale
        cha.append(tr.stats.channel); scale.append(float(sc.iloc[0]) if len(sc) else np.nan); lat.append(la); lon.append(lo)
    np.savez_compressed(p + ".tmp.npz", data=np.array(data, dtype=object), stations=np.array(names), fs=np.array(fs),
                        dist=np.array(dist), start=str(a), channel=np.array(cha), scale=np.array(scale),
                        lat=np.array(lat), lon=np.array(lon), allow_pickle=True)
    os.replace(p + ".tmp.npz", p)
    return len(names)


def _fetch(args):
    try:
        return fetch_one(*args)
    except Exception as ex:
        return "error " + repr(ex)[:120]


def fetch(procs=8, sub="wave"):
    os.makedirs(os.path.join(W, sub), exist_ok=True)
    R = pd.read_csv(os.path.join(W, "refs.csv"), parse_dates=["t0", "t1"])
    S = stations()
    todo = [r for r in R.to_dict("records") if not os.path.exists(os.path.join(W, sub, f"{r['id']}.npz"))]
    print(len(R), "events,", len(todo), "to fetch", flush=True)
    err = 0
    with Pool(procs, init_worker, (Semaphore(4),)) as pool:
        for i, s in enumerate(pool.imap_unordered(_fetch, [(r, S, sub) for r in todo], chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 50 == 0:
                print(f"fetched {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


# ---------------------------------------------------------------- features
def features():
    import obspy
    from su_features import extract_features, FEATURE_NAMES
    R = pd.read_csv(os.path.join(W, "refs.csv"), parse_dates=["t0", "t1"])
    rows = []
    for r in R.to_dict("records"):
        p = os.path.join(W, "wave", f"{r['id']}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        F = []
        for x, fs in zip(z["data"], z["fs"]):
            tr = obspy.Trace(np.asarray(x, np.float64), header=dict(sampling_rate=float(fs)))
            f = extract_features(tr, pre_seconds=PRE_S)
            if np.isfinite(f.get("duration_s", np.nan)):
                F.append(f)
        if not F:
            continue
        m = pd.DataFrame(F).median()
        loc = pd.Timestamp(r["t0"]).tz_convert("US/Pacific")
        rows.append(dict(id=r["id"], cls=r["cls"], volcano=r["volcano"], source=r["source"], n_sta=len(F),
                         **{k: m[k] for k in FEATURE_NAMES},
                         month_sin=np.sin(2 * np.pi * loc.dayofyear / 365.25), month_cos=np.cos(2 * np.pi * loc.dayofyear / 365.25),
                         hour_sin=np.sin(2 * np.pi * loc.hour / 24), hour_cos=np.cos(2 * np.pi * loc.hour / 24)))
    F = pd.DataFrame(rows)
    F.to_csv(os.path.join(W, "features.csv"), index=False)
    print(F.groupby("cls").size(), f"\nwith features: {len(F)} of {len(R)}")


# ---------------------------------------------------------------- long-event features
LBANDS = {"lo": (1, 3), "mid": (3, 8), "hi": (8, 20)}
RMS_W, RMS_STEP = 2.0, 1.0
LONG_FEATURES = ["L_dur_noise_s", "L_dur50_s", "L_dur25_s", "L_dur10_s", "L_rise_s", "L_rise_frac", "L_decay_s",
                 "L_time_centroid", "L_first_quarter_energy", "L_n_pulses", "L_pulse_spacing_s", "L_env_flatness",
                 "L_fi_early", "L_fi_peak", "L_fi_late", "L_fi_change", "L_dur_hi_over_lo", "L_peak_lag_hi_lo_s"]
# L_snr_db is kept in the table but not used: it measures size and distance, and the known mass movements are big
# events while the catalog su are mostly small, so a classifier must not learn type from size


def _rms(x, fs):
    n, k = int(RMS_W * fs), int(RMS_STEP * fs)
    c = np.cumsum(np.r_[0, x.astype(np.float64) ** 2])
    i = np.arange(0, len(x) - n, k)
    return np.sqrt((c[i + n] - c[i]) / n)


def long_features(x, fs):
    """Features of a whole event on one vertical trace starting LONG_PRE s before the catalog start: the 2-s RMS
    envelope (1-s steps) in 1-20 Hz and in three bands. Durations are scale-free (fractions of the peak) or relative
    to the pre-event noise (median RMS of the first LONG_PRE - 30 s); the event is the run of envelope above twice the
    noise around the peak, allowing gaps up to 30 s (pulses of one flow)."""
    import scipy.signal as ss
    from scipy.ndimage import uniform_filter1d
    nan = {k: np.nan for k in LONG_FEATURES + ["L_snr_db"]}
    x = np.asarray(x, np.float64)
    if len(x) < (LONG_PRE + 60) * fs or not np.isfinite(x).all() or np.allclose(x, 0):
        return nan
    x = ss.detrend(x)
    env = {}
    for b, (f1, f2) in [("all", (1, 20))] + list(LBANDS.items()):
        f2 = min(f2, 0.45 * fs)
        env[b] = _rms(ss.sosfiltfilt(ss.butter(4, [f1, f2], "bandpass", fs=fs, output="sos"), x), fs)
    e = env["all"]
    npre = int((LONG_PRE - 30) / RMS_STEP)
    noise = np.median(e[:npre])
    if not noise > 0:
        return nan
    i0 = int((LONG_PRE - 30) / RMS_STEP)                                 # search from 30 s before the catalog start
    ip = i0 + int(np.argmax(e[i0:]))
    pk = e[ip]
    out = dict(L_snr_db=20 * np.log10(pk / noise))           # reported, not a classifier feature
    above = e > 2 * noise
    gap = int(30 / RMS_STEP)
    a = ip
    while a > i0 and (above[a - 1] or above[max(i0, a - gap):a].any()):
        a -= 1
    b = ip
    while b < len(e) - 1 and (above[b + 1] or above[b + 1:b + 1 + gap].any()):
        b += 1
    out["L_dur_noise_s"] = (b - a) * RMS_STEP
    for f, k in [(0.5, "L_dur50_s"), (0.25, "L_dur25_s"), (0.1, "L_dur10_s")]:   # inside the event and above 2x noise, so
        out[k] = float((e[a:b + 1] >= max(f * pk, 2 * noise)).sum() * RMS_STEP)  # weak events do not count noise as event
    out["L_rise_s"] = (ip - a) * RMS_STEP
    out["L_decay_s"] = (b - ip) * RMS_STEP
    out["L_rise_frac"] = out["L_rise_s"] / max(out["L_dur_noise_s"], RMS_STEP)
    seg = np.maximum(e[a:b + 1] ** 2 - noise ** 2, 0)
    if seg.sum() > 0 and len(seg) > 1:
        tt = np.arange(len(seg))
        out["L_time_centroid"] = float((seg * tt).sum() / seg.sum() / (len(seg) - 1))
        out["L_first_quarter_energy"] = float(seg[:max(1, len(seg) // 4)].sum() / seg.sum())
        out["L_env_flatness"] = float(np.exp(np.mean(np.log(e[a:b + 1] + 1e-30))) / np.mean(e[a:b + 1]))
    sm = uniform_filter1d(e, int(5 / RMS_STEP))
    pks, _ = ss.find_peaks(sm[a:b + 1], height=0.3 * sm[a:b + 1].max(), distance=int(10 / RMS_STEP), prominence=0.15 * sm[a:b + 1].max())
    out["L_n_pulses"] = float(max(len(pks), 1))
    out["L_pulse_spacing_s"] = float(np.median(np.diff(pks)) * RMS_STEP) if len(pks) > 1 else 0.0
    fi = lambda i, j: float(np.log10((env["hi"][i:j] ** 2).sum() / max((env["lo"][i:j] ** 2).sum(), 1e-30)))
    n3 = max(1, (b - a) // 3)
    out["L_fi_early"] = fi(a, max(a + 1, ip))
    out["L_fi_peak"] = fi(max(a, ip - 2), ip + 3)
    out["L_fi_late"] = fi(b - n3, b + 1)
    out["L_fi_change"] = out["L_fi_late"] - out["L_fi_early"]
    dur = lambda en: float((en[a:b + 1] >= 0.25 * en[a:b + 1].max()).sum())
    out["L_dur_hi_over_lo"] = dur(env["hi"]) / max(dur(env["lo"]), 1.0)
    out["L_peak_lag_hi_lo_s"] = float((np.argmax(env["hi"][a:b + 1]) - np.argmax(env["lo"][a:b + 1])) * RMS_STEP)
    return out


def features_long():
    R = pd.read_csv(os.path.join(W, "refs.csv"))
    rows = []
    for r in R.to_dict("records"):
        p = os.path.join(W, "wave_long", f"{r['id']}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        F = [f for f in (long_features(x, fs) for x, fs in zip(z["data"], z["fs"])) if np.isfinite(f["L_dur_noise_s"])]
        if F:
            rows.append(dict(id=r["id"], n_sta_long=len(F), **pd.DataFrame(F).median().to_dict()))
    F = pd.DataFrame(rows)
    F.to_csv(os.path.join(W, "features_long.csv"), index=False)
    print(f"long features for {len(F)} of {len(R)} events")


# ---------------------------------------------------------------- multi-station features
MULTI_FEATURES = ["M_amp_spread", "M_amp_vs_summit_slope", "M_peak_time_spread_s", "M_peak_time_vs_summit_s_per_km",
                  "M_peak_time_vs_summit_rho", "M_env_similarity", "M_centroid_shift_km", "M_centroid_shift_rho",
                  "M_fi_spread", "M_dur_spread"]


def multi_features(z, summit):
    """Features of how the event looks across stations, without the source location. Envelopes: 2-s RMS (1-s steps),
    1-20 Hz, in m/s (counts / sensitivity; stations without a velocity sensitivity are left out of the amplitude
    features). Distances are station distances from the summit (or crater), since sources start high:
      amp_spread             std of log10 peak velocity over stations (a point source close to one station: large)
      amp_vs_summit_slope    log10 peak velocity per km of station distance from the summit (summit source: negative)
      peak_time_spread_s     spread (IQR) of the station envelope peak times; a point source peaks everywhere within
                             seconds, a moving flow at different times
      peak_time_vs_summit    slope (s/km) and rank correlation of peak time with station distance from the summit:
                             positive = the source moves down, away from the summit
      env_similarity         median correlation of the normalised envelopes between station pairs
      centroid_shift_km      amplitude-weighted mean station distance from the summit, late half of the event minus
                             early half, and its rank correlation with time through the event (energy moving down)
      fi_spread, dur_spread  spread over stations of the frequency index (8-20 / 1-3 Hz) and of the duration above
                             a quarter of the peak"""
    import scipy.signal as ss
    from scipy.stats import spearmanr
    nan = {k: np.nan for k in MULTI_FEATURES}
    E, D, A, FI, DUR, okamp = [], [], [], [], [], []
    for x, fs, la, lo, sc in zip(z["data"], z["fs"], z["lat"], z["lon"], z["scale"]):
        x = np.asarray(x, np.float64)
        if len(x) < (LONG_PRE + 60) * fs or np.allclose(x, 0) or not np.isfinite(x).all():
            continue
        x = ss.detrend(x)
        hi = min(20, 0.45 * fs)
        e = _rms(ss.sosfiltfilt(ss.butter(4, [1, hi], "bandpass", fs=fs, output="sos"), x), fs)
        el = _rms(ss.sosfiltfilt(ss.butter(4, [1, 3], "bandpass", fs=fs, output="sos"), x), fs)
        eh = _rms(ss.sosfiltfilt(ss.butter(4, [8, hi], "bandpass", fs=fs, output="sos"), x), fs)
        noise = np.median(e[:int((LONG_PRE - 30) / RMS_STEP)])
        i0 = int((LONG_PRE - 30) / RMS_STEP)
        if not noise > 0 or e[i0:].max() < 3 * noise:                    # station did not record the event
            continue
        E.append(e); D.append(km(la, lo, *summit))
        ip = i0 + int(np.argmax(e[i0:]))
        w = slice(max(i0, ip - 10), ip + 11)
        FI.append(np.log10((eh[w] ** 2).sum() / max((el[w] ** 2).sum(), 1e-30)))
        DUR.append(float((e[i0:] >= max(0.25 * e[i0:].max(), 2 * noise)).sum()))
        A.append(np.log10(e[i0:].max() / sc) if np.isfinite(sc) and sc > 0 else np.nan)
    if len(E) < 3:
        return nan
    n = min(len(e) for e in E)
    E = np.array([e[:n] for e in E]); D = np.array(D); A = np.array(A)
    i0 = int((LONG_PRE - 30) / RMS_STEP)
    out = {}
    ok = np.isfinite(A)
    out["M_amp_spread"] = float(np.std(A[ok])) if ok.sum() >= 3 else np.nan
    out["M_amp_vs_summit_slope"] = float(np.polyfit(D[ok], A[ok], 1)[0]) if ok.sum() >= 3 and np.ptp(D[ok]) > 1 else np.nan
    tp = np.array([i0 + np.argmax(e[i0:]) for e in E]) * RMS_STEP
    out["M_peak_time_spread_s"] = float(np.subtract(*np.percentile(tp, [75, 25])))
    out["M_peak_time_vs_summit_s_per_km"] = float(np.polyfit(D, tp, 1)[0]) if np.ptp(D) > 1 else np.nan
    out["M_peak_time_vs_summit_rho"] = float(spearmanr(D, tp)[0]) if np.ptp(D) > 1 and np.ptp(tp) > 0 else 0.0
    En = E[:, i0:] / E[:, i0:].max(1, keepdims=True)
    c = np.corrcoef(En)
    out["M_env_similarity"] = float(np.median(c[np.triu_indices(len(E), 1)]))
    # energy centroid in station distance from the summit, through the event (stack of normalised envelopes above 0.25)
    stack = En.mean(0)
    k = np.where(stack >= 0.25 * stack.max())[0]
    if len(k) >= 4 and np.ptp(D) > 1:
        a_, b_ = k[0], k[-1]
        cen = (En[:, a_:b_ + 1] * D[:, None]).sum(0) / np.maximum(En[:, a_:b_ + 1].sum(0), 1e-30)
        h = len(cen) // 2
        out["M_centroid_shift_km"] = float(cen[h:].mean() - cen[:max(h, 1)].mean())
        out["M_centroid_shift_rho"] = float(spearmanr(np.arange(len(cen)), cen)[0]) if np.ptp(cen) > 0 else 0.0
    else:
        out["M_centroid_shift_km"], out["M_centroid_shift_rho"] = 0.0, 0.0
    out["M_fi_spread"] = float(np.std(FI))
    out["M_dur_spread"] = float(np.std(np.log10(np.maximum(DUR, 1))))
    out["M_n_sta"] = len(E)
    return out


def features_multi():
    R = pd.read_csv(os.path.join(W, "refs.csv"))
    rows = []
    for r in R.to_dict("records"):
        p = os.path.join(W, "wave_multi", f"{r['id']}.npz")
        if not os.path.exists(p):
            continue
        rows.append(dict(id=r["id"], **multi_features(np.load(p, allow_pickle=True), VOLC[r["volcano"]])))
    F = pd.DataFrame(rows)
    F.to_csv(os.path.join(W, "features_multi.csv"), index=False)
    print(f"multi-station features for {F.M_env_similarity.notna().sum()} of {len(R)} events (>= 3 stations recording)")


# ---------------------------------------------------------------- test
def test():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import RepeatedStratifiedKFold
    from sklearn.metrics import confusion_matrix, balanced_accuracy_score
    from su_features import FEATURE_NAMES
    F = pd.read_csv(os.path.join(W, "features.csv"))
    F = F[F.cls.isin(CLASSES)].reset_index(drop=True)
    PHYS, CTX = list(FEATURE_NAMES), ["month_sin", "month_cos", "hour_sin", "hour_cos"]
    sets = {"physics": PHYS, "context": CTX, "physics + context": PHYS + CTX}
    lp = os.path.join(W, "features_long.csv")
    if os.path.exists(lp):                                      # long-event features, one window for every event
        F = F.merge(pd.read_csv(lp), on="id", how="inner").reset_index(drop=True)
        sets = {"short physics": PHYS, "long physics": LONG_FEATURES, "short + long physics": PHYS + LONG_FEATURES,
                "context": CTX, "all": PHYS + LONG_FEATURES + CTX}
        PHYS = PHYS + LONG_FEATURES
    mp = os.path.join(W, "features_multi.csv")
    if os.path.exists(mp):                                     # multi-station features; M_n_sta is not used (network size)
        F = F.merge(pd.read_csv(mp), on="id", how="left").reset_index(drop=True)
        sets = {"short physics": list(FEATURE_NAMES), "long physics": LONG_FEATURES, "multi-station": MULTI_FEATURES,
                "long + multi": LONG_FEATURES + MULTI_FEATURES, "all physics": list(FEATURE_NAMES) + LONG_FEATURES + MULTI_FEATURES,
                "context": CTX, "all": list(FEATURE_NAMES) + LONG_FEATURES + MULTI_FEATURES + CTX}
        PHYS = PHYS + MULTI_FEATURES
    X_all = F[PHYS + CTX].fillna(F[PHYS + CTX].median())
    y = F.cls.to_numpy()
    rf = lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=16)
    L, R = [f"events with features: {len(F)}\n{F.groupby(['cls', 'volcano']).size().unstack(fill_value=0).to_string()}"], {}
    labs = [c for c in CLASSES if c in set(y)]

    def report(name, yt, yp):
        cm = confusion_matrix(yt, yp, labels=labs)
        rec = {c: round(float(cm[i, i] / max(cm[i].sum(), 1)), 2) for i, c in enumerate(labs)}
        ba = round(float(balanced_accuracy_score(yt, yp)), 2)
        R[name] = dict(balanced_accuracy=ba, recall=rec, confusion=cm.tolist())
        L.append(f"\n{name}: balanced accuracy {ba} (chance {1 / len(labs):.2f}); recall " + ", ".join(f"{c} {v}" for c, v in rec.items()))
        L.append("  confusion (rows true, columns predicted: " + ", ".join(labs) + ")\n" +
                 "\n".join(f"  {c:15s} " + " ".join(f"{v:4d}" for v in row) for c, row in zip(labs, cm)))

    # 1. all six classes, repeated stratified 5-fold
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=0)
    for nm, cols in sets.items():
        yt, yp = [], []
        for tr, te in cv.split(X_all, y):
            m = rf().fit(X_all.iloc[tr][cols], y[tr])
            yt += list(y[te]); yp += list(m.predict(X_all.iloc[te][cols]))
        report(f"6 classes, 5-fold x3, {nm}", yt, yp)
    # 2. mass movements only (the four ESEC / flow-log types), leave one volcano out
    mm = F.cls.isin(["rockfall", "ice fall", "snow avalanche", "debris flow"]).to_numpy()
    for nm, cols in sets.items():
        yt, yp = [], []
        for v in F[mm].volcano.unique():
            te = mm & (F.volcano == v).to_numpy()
            tr = mm & ~te
            if te.sum() == 0 or len(set(y[tr])) < 2:
                continue
            m = rf().fit(X_all[tr][cols], y[tr])
            yt += list(y[te]); yp += list(m.predict(X_all[te][cols]))
        labs_mm = [c for c in labs if c in ["rockfall", "ice fall", "snow avalanche", "debris flow"]]
        labs_bak, labs[:] = labs[:], labs_mm
        report(f"4 mass-movement types, leave one volcano out, {nm}", yt, yp)
        labs[:] = labs_bak
    # 3. feature importance (physics + context, all classes)
    # 2b. pairs within one volcano
    from sklearn.model_selection import StratifiedKFold, cross_val_predict
    for v, a_, b_ in [("Rainier", "rockfall", "snow avalanche"), ("Helens", "debris flow", "snow avalanche"), (None, "icequake", "summit LF")]:
        sel = F.cls.isin([a_, b_]).to_numpy() & ((F.volcano == v).to_numpy() if v else True)
        txt = []
        for nm, cols in sets.items():
            acc = np.mean([balanced_accuracy_score(y[sel], cross_val_predict(rf(), X_all[sel][cols], y[sel], cv=StratifiedKFold(5, shuffle=True, random_state=s_)))
                           for s_ in range(5)])
            R[f"pair {v} {a_} / {b_} {nm}"] = round(float(acc), 2)
            txt.append(f"{nm} {acc:.2f}")
        L.append(f"\npair {v or 'all'}: {a_} ({(sel & (y == a_)).sum()}) vs {b_} ({(sel & (y == b_)).sum()}), balanced accuracy (chance 0.50): " + ", ".join(txt))
    m = rf().fit(X_all[PHYS + CTX], y)
    imp = pd.Series(m.feature_importances_, PHYS + CTX).sort_values(ascending=False)
    R["importance"] = imp.round(3).to_dict()
    L.append("\nfeature importance (physics + context, all events): " + ", ".join(f"{k} {v:.3f}" for k, v in imp.head(12).items()))
    # 4. class medians of the most useful features
    top = [k for k in imp.index if k in PHYS][:6]
    L.append("\nclass medians:\n" + F.groupby("cls")[top].median().round(2).to_string())
    json.dump(R, open(os.path.join(OUT, "feasibility.json"), "w"), indent=1)
    open(os.path.join(OUT, "feasibility.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


# ---------------------------------------------------------------- noise test
# The known mass movements are big (median of the 3 best stations ~30-39 dB, 1-20 Hz 2-s RMS peak / pre-event noise);
# catalog su are small (same measure from trends/amps.parquet, 50k random su: 10% 11, 25% 14, median 17.5, 75% 22,
# 90% 27 dB; the two measures agree on the 168 summit LF events, median difference 0.4 dB). Do the long and multi-station
# features still tell the types apart once the known events are made as small as catalog su?
#   fetch_noise  real noise at the same stations: the same 12-minute window 1, 2, 3 or 4 days before (first quiet one per
#                station: 1-20 Hz envelope max < NOISE_QUIET x its median, < 1% zeros) -> W/noise/<id>.npz
#   noise_test   each event is scaled down by one gain for all stations (relative amplitudes and timing kept) so that the
#                median of its 3 best station SNRs equals the target, and the real noise is added at the event-day noise
#                level of each station. Stations then drop out as in reality (multi_features needs a peak >= 3x noise).
#                Long features from the 3 best stations, multi-station features from all. Events already at or below the
#                target are left as they are. Tests per target:
#                  A  trained on the clean (big) events, applied to the faded ones: the real use, learn on big known events
#                  B  trained and tested on faded events: is the information still in the waveforms at that size
#                -> data/subtype/noise_test.txt, .json
NOISE_LEVELS = [None, 30.0, 24.0, 18.0, 12.0]                 # None = clean (same stations, same feature code)
NOISE_DAYS = [-1, -2, -3, -4]
NOISE_QUIET = 5.0
MASS = ["rockfall", "ice fall", "snow avalanche", "debris flow"]


def _env1(x, fs):
    import scipy.signal as ss
    x = ss.detrend(np.asarray(x, np.float64))
    return _rms(ss.sosfiltfilt(ss.butter(4, [1, min(20, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x), fs)


def fetch_noise_one(r):
    p = os.path.join(W, "noise", f"{r['id']}.npz")
    m = os.path.join(W, "wave_multi", f"{r['id']}.npz")
    if os.path.exists(p) or not os.path.exists(m):
        return "skip"
    from obspy import UTCDateTime
    from other_volcanoes import raw_station
    z = np.load(m, allow_pickle=True)
    t0 = UTCDateTime(pd.Timestamp(r["t0"]).to_pydatetime())
    data, off = [], []
    for ns, cha, fs, x in zip(z["stations"], z["channel"], z["fs"], z["data"]):
        got, od = np.array([], np.float32), 0
        for d in NOISE_DAYS:
            a, b = t0 + d * 86400 - LONG_PRE, t0 + d * 86400 + LONG_POST
            st = raw_station(str(ns), a, b).select(component="Z")
            st = [tr for tr in st if tr.stats.sampling_rate == fs] if len(st) else []
            if not st:
                continue
            tr = max(st, key=lambda t: t.stats.npts)
            n = tr.data.astype(np.float32)
            if len(n) < 0.95 * len(x) or (n == 0).mean() > 0.01:
                continue
            e = _env1(n, fs)
            if e.max() < NOISE_QUIET * np.median(e):
                got, od = n, d
                break
        data.append(got); off.append(od)
    np.savez_compressed(p + ".tmp.npz", data=np.array(data, dtype=object), offset_days=np.array(off), allow_pickle=True)
    os.replace(p + ".tmp.npz", p)
    return int(sum(len(x) > 0 for x in data))


def _fetch_noise(r):
    try:
        return fetch_noise_one(r)
    except Exception as ex:
        return "error " + repr(ex)[:120]


def fetch_noise(procs=8):
    os.makedirs(os.path.join(W, "noise"), exist_ok=True)
    R = pd.read_csv(os.path.join(W, "refs.csv"))
    todo = [r for r in R[R.cls.isin(MASS)].to_dict("records") if not os.path.exists(os.path.join(W, "noise", f"{r['id']}.npz"))]
    print(len(todo), "events to fetch noise for", flush=True)
    err = 0
    with Pool(procs, init_worker, (Semaphore(4),)) as pool:
        for i, s in enumerate(pool.imap_unordered(_fetch_noise, todo, chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 20 == 0:
                print(f"noise {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("NOISE_DONE", err, "errors", flush=True)


def degrade(z, nz, target_db, rng):
    """Stations with real noise; each trace scaled by one gain g and the noise (scaled to the station's event-day noise
    level) added. Returns the new station set (dict like the npz), the clean event SNR (dB) and the per-station clean SNR."""
    npre, i0 = int((LONG_PRE - 30) / RMS_STEP), int((LONG_PRE - 30) / RMS_STEP)
    keep, snr, n0 = [], [], []
    for i, (x, fs) in enumerate(zip(z["data"], z["fs"])):
        n = nz["data"][i]
        x = np.asarray(x, np.float64)
        if len(n) == 0 or len(x) < (LONG_PRE + 60) * fs or np.allclose(x, 0) or not np.isfinite(x).all():
            continue
        e = _env1(x, fs)
        no = np.median(e[:npre])
        if not no > 0:
            continue
        keep.append(i); snr.append(e[i0:].max() / no); n0.append(no)
    if len(keep) < 3:
        return None, np.nan, None
    snr = np.array(snr)
    ev_db = 20 * np.log10(np.median(np.sort(snr)[-3:]))
    if target_db is None or ev_db <= target_db:
        noise = None
    else:
        noise = []
    for j, i in enumerate(keep if noise is not None else []):     # one random noise segment per station, fixed for all gains
        x, fs = z["data"][i], z["fs"][i]
        n = np.asarray(nz["data"][i], np.float64)
        k = int(rng.integers(0, len(n) - len(x) + 1)) if len(n) > len(x) else 0
        n = n[k:k + len(x)]
        noise.append((n - n.mean()) * (n0[j] / np.median(_env1(n, fs))))

    def build(g):
        out = {k: [] for k in ["data", "fs", "lat", "lon", "scale", "stations"]}
        for j, i in enumerate(keep):
            x, fs = np.asarray(z["data"][i], np.float64), z["fs"][i]
            if g < 1:
                n = noise[j]
                x = g * (x[:len(n)] - x.mean()) + n
            for kk, v in [("data", x), ("fs", fs), ("lat", z["lat"][i]), ("lon", z["lon"][i]), ("scale", z["scale"][i]), ("stations", str(z["stations"][i]))]:
                out[kk].append(v)
        return {k: (np.array(v, dtype=object) if k == "data" else np.array(v)) for k, v in out.items()}

    def measured(d):                                              # the same SNR measure on the faded traces
        s_ = []
        for x, fs in zip(d["data"], d["fs"]):
            e = _env1(x, fs)
            s_.append(e[i0:].max() / max(np.median(e[:npre]), 1e-30))
        return 20 * np.log10(np.median(np.sort(s_)[-3:]))

    if target_db is None or ev_db <= target_db:
        return build(1.0), ev_db, snr
    g = 10 ** ((target_db - ev_db) / 20)
    for _ in range(4):                                            # the added noise is not exactly the event-day noise:
        d = build(g)                                              # correct the gain on the measured SNR
        err = target_db - measured(d)
        if abs(err) < 0.5:
            break
        g = min(1.0, g * 10 ** (err / 20))
    return d, ev_db, snr


def noise_features():
    R = pd.read_csv(os.path.join(W, "refs.csv"))
    R = R[R.cls.isin(MASS)]
    rng = np.random.default_rng(11)
    rows = []
    for r in R.to_dict("records"):
        pm, pn = os.path.join(W, "wave_multi", f"{r['id']}.npz"), os.path.join(W, "noise", f"{r['id']}.npz")
        if not (os.path.exists(pm) and os.path.exists(pn)):
            continue
        z, nz = np.load(pm, allow_pickle=True), np.load(pn, allow_pickle=True)
        for lvl in NOISE_LEVELS:
            d, ev_db, snr = degrade(z, nz, lvl, rng)
            if d is None:
                break
            best = np.argsort(snr)[-3:]
            L = [f for f in (long_features(d["data"][i], d["fs"][i]) for i in best) if np.isfinite(f["L_dur_noise_s"])]
            Lm = pd.DataFrame(L).median().to_dict() if L else {}
            rows.append(dict(id=r["id"], cls=r["cls"], volcano=r["volcano"], level="clean" if lvl is None else f"{lvl:.0f} dB",
                             clean_db=round(float(ev_db), 1), faded=lvl is not None and ev_db > lvl, n_long=len(L),
                             **Lm, **multi_features(d, VOLC[r["volcano"]])))
    F = pd.DataFrame(rows)
    F.to_csv(os.path.join(W, "features_noise.csv"), index=False)
    print(F.groupby(["level", "cls"]).size().unstack(), flush=True)


def noise_test():
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import balanced_accuracy_score
    from scipy.stats import mannwhitneyu
    F = pd.read_csv(os.path.join(W, "features_noise.csv"))
    COLS = LONG_FEATURES + MULTI_FEATURES
    levels = ["clean"] + [f"{l:.0f} dB" for l in NOISE_LEVELS[1:]]
    clean = F[F.level == "clean"].set_index("id")
    rf = lambda: RandomForestClassifier(n_estimators=400, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=16)
    tasks = {"Rainier rockfall vs snow avalanche": (F.volcano == "Rainier") & F.cls.isin(["rockfall", "snow avalanche"]),
             "Helens debris flow vs snow avalanche": (F.volcano == "Helens") & F.cls.isin(["debris flow", "snow avalanche"]),
             "4 mass-movement types, all volcanoes": F.cls.isin(MASS)}
    R, L = {}, ["noise test: known mass movements faded to catalog-su size with real noise from the days before; long + multi-station "
                "features; balanced accuracy, 5-fold x5\n  catalog su (median of 3 best stations): 10% 11, 25% 14, median 17.5, "
                "75% 22, 90% 27 dB"]
    for tn, sel in tasks.items():
        ids = clean.index[clean.index.isin(F[sel].id)]
        y = clean.loc[ids, "cls"].to_numpy()
        R[tn] = {}
        L.append(f"\n{tn} ({', '.join(f'{c} {n}' for c, n in zip(*np.unique(y, return_counts=True)))}); chance "
                 f"{1 / len(set(y)):.2f}")
        for lv in levels:
            D = F[F.level == lv].set_index("id").reindex(ids)
            Xc, Xd = clean.loc[ids, COLS], D[COLS]
            med = Xc.median()
            Xc, Xd = Xc.fillna(med), Xd.fillna(med)
            a_, b_ = [], []
            for s in range(5):
                pa, pb = np.empty(len(y), object), np.empty(len(y), object)
                for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(Xc, y):
                    pa[te] = rf().fit(Xc.iloc[tr], y[tr]).predict(Xd.iloc[te])
                    pb[te] = rf().fit(Xd.iloc[tr], y[tr]).predict(Xd.iloc[te])
                a_.append(balanced_accuracy_score(y, pa)); b_.append(balanced_accuracy_score(y, pb))
            R[tn][lv] = dict(A_big_to_small=round(float(np.mean(a_)), 2), B_same_size=round(float(np.mean(b_)), 2),
                             faded_share=round(float(D.faded.mean()), 2), n_sta_median=float(D.M_n_sta.median()),
                             no_multi=round(float(D.M_env_similarity.isna().mean()), 2))
            r = R[tn][lv]
            L.append(f"  {lv:7s} A trained big -> tested faded {r['A_big_to_small']:.2f} | B same size {r['B_same_size']:.2f} | "
                     f"faded {r['faded_share']:.0%}, stations recording (median) {r['n_sta_median']:.0f}, "
                     f"too few for multi-station {r['no_multi']:.0%}")
    # the two physical signatures of rockfall vs avalanche at Rainier, at each size
    sel = (F.volcano == "Rainier") & F.cls.isin(["rockfall", "snow avalanche"])
    L.append("\nRainier rockfall vs snow avalanche, medians (Mann-Whitney p)")
    R["signatures"] = {}
    for k in ["M_peak_time_spread_s", "M_env_similarity", "L_env_flatness", "M_fi_spread"]:
        txt, R["signatures"][k] = [], {}
        for lv in levels:
            G = F[sel & (F.level == lv)]
            a, b = G[G.cls == "rockfall"][k].dropna(), G[G.cls == "snow avalanche"][k].dropna()
            p = mannwhitneyu(a, b).pvalue if len(a) > 2 and len(b) > 2 else np.nan
            R["signatures"][k][lv] = dict(rockfall=round(float(a.median()), 2), avalanche=round(float(b.median()), 2), p=float(p))
            txt.append(f"{lv} {a.median():.2f}/{b.median():.2f} (p {p:.3f})")
        L.append(f"  {k:22s} " + "  ".join(txt))
    json.dump(R, open(os.path.join(OUT, "noise_test.json"), "w"), indent=1)
    open(os.path.join(OUT, "noise_test.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["refs", "fetch", "features", "fetch_long", "features_long", "fetch_multi", "features_multi", "test",
                                     "fetch_noise", "noise_features", "noise_test"])
    a = ap.parse_args()
    dict(refs=refs, fetch=fetch, features=features, fetch_long=lambda: fetch(sub="wave_long"), features_long=features_long,
         fetch_multi=lambda: fetch(sub="wave_multi"), features_multi=features_multi,
         test=test, fetch_noise=fetch_noise, noise_features=noise_features, noise_test=noise_test)[a.step]()
