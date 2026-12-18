"""Event-level (network) classifier: QuakeXNet per-station probabilities + picker + amplitude + time features over
every station within 22 km of the summit, one GBM per event. Trained on events before 2021, scored on the Rainier
benchmark (bench.py, 2021-2022, gold tiers).

Events (sample): PNSN eq / px / su with an analyst trace at a RAINIER station (quakexnet_retrain_vel events.csv) and
curated summit su (summit_su.py, status su), 2010-2022; train = before 2021 (eq, PNSN su, curated capped at N_CLS
events per class), test = the benchmark events + every curated 2021-2022 event.

Stages (out dir holds events.csv, wave/<id>.npz, picks.csv, qxn.csv, feats.csv, report.txt):
  ~/miniconda3/envs/surface/bin/python src/retrain/event_net.py sample --out /data/wsd01/ak287/event_net
  ~/miniconda3/envs/surface/bin/python src/retrain/event_net.py fetch --out ... --procs 24
      wave/<id>.npz: data (S,3,18000) counts 100 Hz ZNE from tref-60 s (pick_summit format, for the pickers),
      vel (S,3,14000) float16 ground velocity 50 Hz ENZ from tref-110 s, scaled per station; amp (S,) its scale (m/s)
  PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/pick_summit.py pick --out ...
  ~/miniconda3/envs/surface/bin/python src/retrain/event_net.py qxn --out ... --models v6=... v13=...
      qxn.csv: per event-station and model, the class probabilities of the most event-like of the windows starting
      tref-40 .. tref+20 s (every 10 s), like the detector sliding over the event; amp = Z 1-20 Hz peak velocity
      from tref-20 to +60 s; snr_db = max 2 s RMS there over the median 2 s RMS of tref-100 .. -30 s
  ~/miniconda3/envs/surface/bin/python src/retrain/event_net.py fit --out ...   -> feats.csv, report.txt
"""
import os, sys, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "4")             # sklearn HGB hangs for hours on the shared box otherwise
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from pick_summit import STATIONS, km, SR, WIN_PRE, WIN_POST
from summit_su import NEAR, PTH

V, SU, BENCH = "/data/wsd01/ak287/quakexnet_retrain_vel", "/data/wsd01/ak287/summit_su", "/data/wsd01/ak287/bench"
TEST_FROM, N_CLS = 2021, 800
PRE, POST, FS = 110, 170, 50                          # velocity trace, as build_dataset.py
STARTS = np.arange(-40, 21, 10)                       # QuakeXNet window starts relative to tref, s
RMS_S = 2                                             # SNR moving-RMS window, s (peak / median saturated: noise alone gave ~15 dB)
BAND_PREF = "HEB"
BAD_SPANS = [tuple(r) for r in pd.read_csv(os.path.join(HERE, "..", "..", "data", "station_qc", "bad_spans.csv"))
             [["station", "start", "end"]].itertuples(index=False)]   # station-periods left out of the features: broken,
                                                       # dead or noisy (station_qc.py); [start, end) UTC


def sample(out, seed=0):
    e = pd.read_csv(os.path.join(V, "events.csv"))
    from train import RAINIER
    e["year"] = e.onset.str[:4].astype(int)
    e = e[e.station_code.isin(RAINIER) & e.year.between(2010, 2022)]
    e["id"] = e.cls + "_" + e.event_id.astype(str)
    ev = e.groupby("id").agg(cls=("cls", "first"), tref=("onset", "min"), year=("year", "first")).reset_index()
    ev["source"] = "pnsn"
    l = pd.read_csv(os.path.join(SU, "events_labelled.csv")).query("status == 'su'")
    l = l.assign(id="cur_" + l.id, cls="su", source="curated", year=l.tref.str[:4].astype(int))
    ev = pd.concat([ev, l[["id", "cls", "tref", "year", "source"]]], ignore_index=True)
    ev["split"] = np.where(ev.year >= TEST_FROM, "test", "train")
    tr = ev[ev.split == "train"]
    tr = tr.groupby(["source", "cls"], group_keys=False).apply(lambda g: g.sample(min(len(g), N_CLS), random_state=seed))
    ev = pd.concat([tr, ev[ev.split == "test"]], ignore_index=True)
    ev["tref"] = pd.to_datetime(ev.tref, utc=True, format="ISO8601").astype(str)
    ev["group"] = ev.source + "_" + ev.cls
    ev["sta"] = ";".join(STATIONS)
    ev.to_csv(os.path.join(out, "events.csv"), index=False)
    print(ev.groupby(["split", "source", "cls"]).size().to_string(), flush=True)


def fetch_one(args):
    r, out = args
    p = os.path.join(out, "wave", f"{r['id']}.npz")
    if os.path.exists(p):
        return
    import obspy
    from obspy import UTCDateTime
    from pnwstore import WaveformClient
    cl = WaveformClient()
    t = UTCDateTime(pd.Timestamp(r["tref"]).strftime("%Y-%m-%dT%H:%M:%S.%f"))
    a, b = t - PRE - 20, t + POST + 20
    data, vel, amp, stas = [], [], [], []
    for ns in STATIONS:
        net, sta = ns.split(".")
        st = obspy.Stream()
        day = UTCDateTime(a.date)
        while day < b and t.year <= 2022:                       # pnwstore (to 2022): one day per request
            try:
                st += cl.get_waveforms(network=net, station=sta, channel="?H?", location="*",
                                       starttime=max(a, day), endtime=min(b, day + 86400 - 0.01))
            except Exception:
                pass
            day += 86400
        if t.year > 2022:                                       # later: IRIS
            from obspy.clients.fdsn import Client
            try:
                st = Client("IRIS", timeout=120).get_waveforms(net, sta, "*", "?H?", a, b)
            except Exception:
                pass
        s = station_arrays(st, t)
        if s is not None:
            data.append(s[0]); vel.append(s[1]); amp.append(s[2]); stas.append(ns)
    np.savez_compressed(p, data=np.array(data), vel=np.array(vel), amp=np.array(amp), stations=np.array(stas),
                        t0=str(t - WIN_PRE))


def station_arrays(st, t):
    """One station's raw ?H? stream around reference time t (UTCDateTime, covering t-PRE-20 .. t+POST+20) ->
    (counts (3, nc) float32 ZNE 100 Hz from t-WIN_PRE, velocity (3, nv) float16 ENZ 50 Hz from t-PRE scaled to
    peak 1, the scale m/s), or None without Z data. Shared by fetch_one and relabel_stream.py."""
    sys.path.insert(0, os.path.join(HERE, ".."))
    from daily_detection_gpu import clean_stream
    from response import to_velocity
    from build_dataset import decimate
    nc, nv = (WIN_PRE + WIN_POST) * SR, (PRE + POST) * FS
    bands = [c for c in BAND_PREF if st.select(channel=c + "HZ")]
    if not bands:
        return None
    try:
        st = clean_stream(st.select(channel=bands[0] + "H?"))
    except Exception:
        return None
    x = np.zeros((3, nc), np.float32)
    sc = st.copy().trim(t - WIN_PRE, t + WIN_POST, pad=True, fill_value=0)
    for tr in sc:
        k = "ZNE".find(tr.stats.channel[-1]) if tr.stats.channel[-1] in "ZNE" else {"1": 1, "2": 2}.get(tr.stats.channel[-1], -1)
        if k >= 0:
            x[k, :min(nc, len(tr.data))] = tr.data[:nc]
    if not np.abs(x[0]).max() > 0:
        return None
    v = np.zeros((3, nv), np.float32)
    try:
        to_velocity(st)
        for tr in st:
            k = {"E": 0, "2": 0, "N": 1, "1": 1, "Z": 2}.get(tr.stats.channel[-1])
            if k is None:
                continue
            tr = decimate(tr.copy()); tr.detrend("demean")
            tr.trim(t - PRE, t + POST, pad=True, fill_value=0)
            v[k, :min(nv, len(tr.data))] = tr.data[:nv]
    except Exception:
        pass
    m = np.abs(v).max()
    return x, (v / (m + 1e-30)).astype(np.float16), m


def fetch(out, procs):
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    with Pool(procs) as p:
        for i, _ in enumerate(p.imap_unordered(fetch_one, [(r, out) for r in ev.to_dict("records")])):
            if i % 100 == 0:
                print("fetched", i, "/", len(ev), flush=True)


def load_qxn(models, dev="cuda"):
    """{name: (model, prep)} from "name=path" strings."""
    import torch
    sys.path.insert(0, os.path.join(HERE, ".."))
    from train import Prep
    from load_model import load_quakexnet
    ms = {}
    for nm in models:
        k, p = nm.split("=")
        cfg = os.path.join(os.path.dirname(p), "config.json")             # v14 onward may train on a dB spectrogram
        logspec = bool(json.load(open(cfg)).get("logspec", False)) if os.path.exists(cfg) else False
        m = load_quakexnet(device=dev); m.load_state_dict(torch.load(p, map_location=dev)); ms[k] = (m.eval(), Prep(m, dev, logspec))
    return ms


def qxn_event(eid, z, ms, dev="cuda"):
    """qxn.csv rows of one event; z holds vel, amp, stations as in wave/<id>.npz."""
    import torch
    sys.path.insert(0, os.path.join(HERE, ".."))
    from train import WIN, CLS
    import scipy.signal as ss
    from scipy.ndimage import uniform_filter1d
    SOS = ss.butter(4, [1, 20], "bandpass", fs=FS, output="sos")
    ok = np.abs(z["vel"][:, 2].astype(np.float32)).max(1) > 0 if len(z["stations"]) else np.zeros(0, bool)
    if not ok.any():
        return []
    vz = z["vel"][ok, 2].astype(np.float64) * z["amp"][ok, None]
    e2 = ss.sosfiltfilt(SOS, vz, axis=-1) ** 2                       # Z 1-20 Hz, m/s
    sig = np.sqrt(e2[:, (PRE - 20) * FS:(PRE + 60) * FS].max(1))
    rms = np.sqrt(np.maximum(uniform_filter1d(e2, RMS_S * FS, axis=-1), 0))           # 2 s moving RMS: SNR = event peak RMS over
    snr = rms[:, (PRE - 20) * FS:(PRE + 60) * FS].max(1) / (np.median(rms[:, (PRE - 100) * FS:(PRE - 30) * FS], 1) + 1e-30)  # typical pre-event RMS
    V_ = torch.tensor(z["vel"][ok].astype(np.float32), device=dev)
    st = [int((PRE + s) * FS) for s in STARTS]
    W = torch.cat([V_[:, :, s:s + WIN] for s in st])            # (n_start * S, 3, WIN)
    rows = []
    for k, (m, prep) in ms.items():
        with torch.no_grad():
            q = torch.softmax(m(prep(W)), -1).cpu().numpy().reshape(len(st), ok.sum(), 4)
        best = (1 - q[:, :, CLS.index("no")]).argmax(0)           # most event-like window per station
        qb = q[best, np.arange(ok.sum())]
        for ns, a, sn, pr in zip(np.asarray(z["stations"])[ok], sig, 20 * np.log10(snr + 1e-30), qb):
            rows.append(dict(id=eid, station=ns, model=k, amp=a, snr_db=round(float(sn), 1), **{f"p_{c}": round(float(pr[i]), 4) for i, c in enumerate(CLS)}))
    return rows


def qxn(out, models):
    ms = load_qxn(models)
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    rows = []
    for j, r in enumerate(ev.itertuples()):
        p = os.path.join(out, "wave", f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        rows += qxn_event(r.id, np.load(p), ms)
        if j % 200 == 0:
            print("qxn", j, "/", len(ev), flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(out, "qxn.csv"), index=False)


def theil(x, y):
    """Robust slope and Pearson r of y on x."""
    if len(x) < 4 or np.ptp(x) == 0:
        return np.nan, np.nan
    i, j = np.triu_indices(len(x), 1)
    d = x[j] - x[i]
    k = d != 0
    return float(np.median((y[j] - y[i])[k] / d[k])), float(np.corrcoef(x, y)[0, 1])


def event_feats(out, model, keep=None):
    """keep: optional set of NET.STA; features are then built from those stations only (e.g. the 17-station network)."""
    ev = pd.read_csv(os.path.join(out, "events.csv"))
    q = pd.read_csv(os.path.join(out, "qxn.csv")).query("model == @model")
    if keep:
        q = q[q.station.isin(keep)]
    qt = pd.to_datetime(q.id.map(ev.set_index("id").tref), utc=True, format="ISO8601")
    bad = np.zeros(len(q), bool)
    for s, t0, t1 in BAD_SPANS:
        bad |= ((q.station == s) & (qt >= pd.Timestamp(t0, tz="UTC")) & (qt < pd.Timestamp(t1, tz="UTC"))).to_numpy()
    q = q[~bad]
    pk = pd.read_csv(os.path.join(out, "picks.csv"))
    win = lambda c: pk[c].where(pk[c + "_t"].between(WIN_PRE - 20, WIN_PRE + 40), 0.0)
    for c in ["volpick_P", "volpick_S", "stead_P", "stead_S", "a4_P", "a4_E"]:
        pk[c + "w"] = win(c)
    m = q.merge(pk, on=["id", "station"], how="left")
    sl = pd.DataFrame(STATIONS, index=["la", "lo", "el"]).T
    m = m.join(sl, on="station")
    m["d_summit"] = km(m.la, m.lo)
    rows = []
    for i, x in m.groupby("id"):
        d = dict(id=i, n_sta=len(x), n_snr10=int((x.snr_db >= 10).sum()))
        det = x[((1 - x.p_no) >= 0.5) & (x.snr_db >= 6)]
        d["n_det"] = len(det)
        for c in ["eq", "px", "su"]:
            d[f"q_{c}_mean"] = det[f"p_{c}"].mean() if len(det) else np.nan
            d[f"q_{c}_vote"] = (det[["p_eq", "p_px", "p_su"]].idxmax(1) == f"p_{c}").mean() if len(det) else np.nan
        top = x.nlargest(3, "amp")                                   # loudest stations ~ closest to the source
        for c in ["eq", "px", "su"]:
            d[f"q_{c}_top3"] = top[f"p_{c}"].mean()
        d["top_d_summit"] = float(np.average(top.d_summit, weights=top.amp))
        ref = x.loc[x.amp.idxmax()]
        dd = km(x.la, x.lo, ref.la, ref.lo)
        la = np.log10(x.amp.to_numpy() + 1e-30)
        d["amp_decay"], d["amp_corr"] = theil(dd, la - la.max())   # log amplitude vs distance from the loudest station
        g = x[x.volpick_Pw >= 0.3]
        d["p_slowness"], d["p_corr"] = theil(km(g.la, g.lo, ref.la, ref.lo), g.volpick_P_t.to_numpy()) if len(g) else (np.nan, np.nan)
        near = x[x.station.isin(NEAR)]
        d["nS"], d["nE"], d["nP"] = (near.volpick_Sw >= PTH).sum(), (near.a4_Ew >= PTH).sum(), (x.a4_Pw >= 0.5).sum()
        d["ps_share"] = ((x.stead_Pw >= 0.3) & (x.stead_Sw >= 0.3)).mean()
        sp = (x.volpick_S_t - x.volpick_P_t)[(x.volpick_Pw >= 0.3) & (x.volpick_Sw >= 0.3)]
        d["sp_med"] = sp[sp.between(0.2, 15)].median()
        rows.append(d)
    f = pd.DataFrame(rows)
    t = pd.to_datetime(ev.tref, utc=True, format="ISO8601").dt.tz_convert("America/Los_Angeles")
    ev = ev.assign(local_hour=t.dt.hour, weekday=t.dt.weekday)
    return ev.merge(f, on="id")


def fit(out, model="v13"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score
    f = event_feats(out, model)
    b = pd.read_csv(os.path.join(BENCH, "events_labelled.csv"))[["id", "tier"]]
    f = f.merge(b, on="id", how="left")
    f.loc[f.source == "curated", "tier"] = "gold"
    f.to_csv(os.path.join(out, "feats.csv"), index=False)
    Q = [c for c in f if c.startswith("q_")]
    PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]
    TIME = ["local_hour", "weekday"]
    sets = {"qxn only": Q, "qxn+pick+amp": Q + PICK + AMP, "qxn+pick+amp+time": Q + PICK + AMP + TIME,
            "pick+amp+time (no qxn)": PICK + AMP + TIME}
    CL = ["eq", "px", "su"]
    tr = f[f.split == "train"]
    te = f[(f.split == "test") & (f.tier == "gold")]
    te_all = f[(f.split == "test") & f.tier.isin(["gold", "silver"])]
    y = tr.cls.map(CL.index).to_numpy()
    w = 1 / pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
    L = [f"QuakeXNet model {model}; train events {tr.groupby('cls').size().to_dict()}; test gold {te.groupby(['source', 'cls']).size().to_dict()}"]
    def conf(name, yt, yp, src):
        r = dict(set=name, n=len(yt), macro_f1=round(f1_score(yt, yp, average="macro"), 3))
        for i, c in enumerate(CL):
            for j, c2 in enumerate(CL):
                r[f"{c}->{c2}"] = round(float((yp[yt == i] == j).mean()), 3)
        for s in ["pnsn", "curated"]:
            k = (src == s) & (yt == 2)
            r[f"su {s}->px"] = round(float((yp[k] == 1).mean()), 3) if k.any() else np.nan
        return r
    R = []
    base = te[[f"q_{c}_mean" for c in CL]].fillna(0).to_numpy().argmax(1)   # no learning: mean over detecting stations
    R.append(conf("baseline: mean qxn prob", te.cls.map(CL.index).to_numpy(), base, te.source.to_numpy()))
    for name, cols in sets.items():
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=w)
        for tag, T_ in [("gold", te), ("gold+silver", te_all)]:
            R.append(conf(f"{name} [{tag}]", T_.cls.map(CL.index).to_numpy(), clf.predict(T_[cols]), T_.source.to_numpy()))
        if name == "qxn+pick+amp+time":
            from sklearn.inspection import permutation_importance
            pi = permutation_importance(clf, te[cols], te.cls.map(CL.index), n_repeats=5, random_state=0, scoring="f1_macro")
            imp = pd.Series(pi.importances_mean, index=cols).sort_values(ascending=False).round(3)
    R = pd.DataFrame(R).set_index("set")
    L.append(R.to_string())
    L.append("\npermutation importance (qxn+pick+amp+time, test gold, macro F1 drop):\n" + imp.head(12).to_string())
    L.append("\nfeature medians (test gold):\n" + te.groupby(["source", "cls"])[["q_px_mean", "q_su_mean", "top_d_summit", "p_slowness", "nS", "nP", "local_hour"]].median().round(2).to_string())
    open(os.path.join(out, f"report_{model}.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def sample_summit(out, n=1000, n_px=300, seed=0):
    """Test B: v3 catalog events <= 5 km from the summit, 2021-2022, any v3 class, with no picker filter; only events
    within EQ_TOL_S of a PNSN earthquake <= EQ_KM are left out. No label: a blast there is impossible, so the px
    share is the error. (amploc env, for D.pkl)"""
    from summit_su import EQ_KM, EQ_TOL_S
    D = pd.read_pickle(os.path.join(HERE, "..", "..", "data", "px_review", "D.pkl"))
    D = D[D.dist_from_summit_km <= 5].copy()
    D["tref"] = pd.to_datetime(D.rounded_start, utc=True, format="ISO8601") + pd.Timedelta(40, "s")
    D = D[D.tref.dt.year.between(TEST_FROM, 2022)]                            # pnwstore ends with 2022
    c = pd.read_csv("/data/whd02/niyiyu_data/PNWML/comcat/metadata.csv", low_memory=False,
                    usecols=["event_id", "source_origin_time", "source_latitude_deg", "source_longitude_deg", "source_type"]).drop_duplicates("event_id")
    c = c[(c.source_type == "earthquake") & (km(c.source_latitude_deg, c.source_longitude_deg) <= EQ_KM)]
    eq_t = np.sort(pd.to_datetime(c.source_origin_time, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
    t = D.tref.astype("int64").to_numpy() / 1e9
    i = np.clip(np.searchsorted(eq_t, t), 1, len(eq_t) - 1)
    D = D[np.minimum(np.abs(eq_t[i] - t), np.abs(eq_t[i - 1] - t)) > EQ_TOL_S]
    r = D.sample(min(n, len(D)), random_state=seed).assign(in_random=True)       # the population
    x = D[(D.most_common_class == "px") & ~D.index.isin(r.index)]                   # + extra v3 px, the hard cases
    D = pd.concat([r, x.sample(min(n_px, len(x)), random_state=seed).assign(in_random=False)])
    ev = pd.DataFrame(dict(id="sum_" + D.event_id.astype(str), cls="unk", tref=D.tref.astype(str), year=D.tref.dt.year,
                           source="summit", split="test", v3_class=D.most_common_class, in_random=D.in_random, group="summit"))
    ev["sta"] = ";".join(STATIONS)
    ev.to_csv(os.path.join(out, "events.csv"), index=False)
    print(len(ev), ev.v3_class.value_counts().to_dict(), flush=True)


def fair(out, summit_out, model="v13"):
    """Feature sets scored on tests whose labels do not come from the pickers: (A) PNSN 2021-2022 events, analyst
    label, every tier; (B) summit events (sample_summit), px share."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score
    f = event_feats(out, model)
    sm = event_feats(summit_out, model)
    Q = [c for c in f if c.startswith("q_")]
    PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]
    TIME = ["local_hour", "weekday"]
    sets = {"qxn only": Q, "qxn+amp": Q + AMP, "qxn+amp+pick": Q + AMP + PICK, "qxn+amp+pick+time": Q + AMP + PICK + TIME,
            "amp+pick+time (no qxn)": AMP + PICK + TIME}
    CL = ["eq", "px", "su"]
    tr = f[f.split == "train"]
    A = f[(f.split == "test") & (f.source == "pnsn")]
    y = tr.cls.map(CL.index).to_numpy()
    w = 1 / pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
    night = ((sm.local_hour < 6) | (sm.local_hour >= 20)).to_numpy()
    SNRB = {"<=3": (0, 3), "4-7": (4, 7), ">=8": (8, 99)}              # stations >= 10 dB; noise-only windows give a median of 2
    bins = lambda d: {b: d.n_snr10.between(lo, hi).to_numpy() for b, (lo, hi) in SNRB.items()}
    ba, bb = bins(A), bins(sm)
    R = []
    def row(name, pa, pb):
        ya = A.cls.map(CL.index).to_numpy()
        r = dict(set=name, A_macro_f1=round(f1_score(ya, pa, average="macro"), 3))
        for i, c in enumerate(CL):
            for j, c2 in enumerate(CL):
                r[f"A {c}->{c2}"] = round(float((pa[ya == i] == j).mean()), 3)
        px = pb == 1
        rnd = sm.in_random.to_numpy().astype(bool)
        for b, k in ba.items():
            r[f"A macro_f1 | n10 {b} (n={k.sum()})"] = round(f1_score(ya[k], pa[k], average="macro"), 3) if k.sum() > 20 else np.nan
        r.update({"B px": px[rnd].mean(), "B px night": px[rnd & night].mean(), "B px day": px[rnd & ~night].mean(),
                  "B eq": (pb[rnd] == 0).mean()})
        for b, k in bb.items():
            r[f"B px | n10 {b} (n={(rnd & k).sum()})"] = px[rnd & k].mean()
            r[f"B px | v3 px, n10 {b} (n={((sm.v3_class == 'px').to_numpy() & k).sum()})"] = px[(sm.v3_class == "px").to_numpy() & k].mean()
        for c in ["px", "su", "eq"]:
            k = (sm.v3_class == c).to_numpy()
            r[f"B px | v3 {c}"] = px[k].mean() if k.any() else np.nan
        R.append(r)
    pr = lambda d: d[[f"q_{c}_mean" for c in CL]].fillna(0).to_numpy().argmax(1)
    row("baseline: mean qxn prob", pr(A), pr(sm))
    for name, cols in sets.items():
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=w)
        row(name, clf.predict(A[cols]), clf.predict(sm[cols]))
    R = pd.DataFrame(R).set_index("set").T
    L = [f"QuakeXNet {model}; train {tr.groupby(['source', 'cls']).size().to_dict()}",
         f"A: PNSN 2021-22, analyst label, all tiers {A.cls.value_counts().to_dict()}",
         f"B: summit (<=5 km) v3 events 2021-22, no picker filter: random {int(sm.in_random.sum())} (rows B px*, B eq) + extra v3 px; "
         f"v3 classes {sm.v3_class.value_counts().to_dict()}, night {night.mean():.2f}",
         R.to_string(float_format=lambda v: f"{v:.3f}")]
    open(os.path.join(out, f"fair_{model}.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["sample", "sample_summit", "fetch", "qxn", "fit", "fair"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--models", nargs="*", default=[])
    ap.add_argument("--model", default="v13")
    ap.add_argument("--summit_out", default="/data/wsd01/ak287/event_net_summit")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "wave"), exist_ok=True)
    if a.stage == "sample":
        sample(a.out)
    elif a.stage == "sample_summit":
        sample_summit(a.out)
    elif a.stage == "fair":
        fair(a.out, a.summit_out, a.model)
    elif a.stage == "fetch":
        fetch(a.out, a.procs)
    elif a.stage == "qxn":
        qxn(a.out, a.models)
    else:
        fit(a.out, a.model)


if __name__ == "__main__":
    main()
