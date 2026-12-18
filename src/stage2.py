"""Stage 2: the event-level classifier of the Mt Rainier catalog (RC3, formerly "catalog v3").

Stage 1 (daily_detection_gpu.py + associate_catalog.py) labels an event by a vote of single-station QuakeXNet
probabilities. Stage 2 looks at each event again with all stations together. For every station within reach:

  1. QuakeXNet v13 probabilities of the most event-like of seven 100 s windows around the onset, plus the Z 1-20 Hz
     peak velocity (amp) and SNR;
  2. PhaseNet (SeisBench "stead" and "volpick" weights): P and S probability and time;
  3. the surface-event onset picker a4 (su_picker.py, mean of 3 seeds): P = surface-event first arrival,
     E = earthquake-like P onset (its reject class).

These become 21 event features (FEATURES), and a gradient-boosted tree classifier gives p_eq, p_px, p_su. The classifier
is fitted on data/stage2/train_features.csv: 2,619 events before 2021 (PNSN eq 800, px 219, su 800; curated summit su 800),
with the production settings (HistGradientBoosting, 300 iterations, learning rate 0.05, class-balanced weights,
random_state 0). Fitting takes about a second, so it is done on load.

Network: the 16 stations of RC3 (STATIONS16), all within ~20 km of the Rainier summit. Two features are measured
relative to the summit (top_d_summit, and nS / nE count stations within 15 km of it), so for another volcano the
classifier has to be refitted on events from that network.

This is relabel_stream.py / event_net.py / pick_summit.py of the catalog pipeline, restated without UW-internal paths:
waveforms come from IRIS FDSN, one request per event and station.

    python stage2.py --events ../outputs/det/catalog/events.csv --out ../outputs/stage2      # t column: onset = t - 25 s
    python stage2.py --events my_events.csv --onset_col onset --out ../outputs/stage2        # your own onsets
Writes <out>/labels.csv (event, onset, n_sta, label, p_eq, p_px, p_su), features.csv, qxn.csv, picks.csv.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "4")   # scikit-learn's gradient boosting can stall on many-core machines otherwise
import sys
import json
import argparse
import warnings
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import scipy.signal as ss
import torch
import obspy
from obspy import UTCDateTime
from scipy.ndimage import uniform_filter1d

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from daily_detection_gpu import clean_stream
from response import to_velocity
import event_classifier as ec

warnings.filterwarnings("ignore")
REPO = os.path.join(HERE, "..")
TRAIN_CSV = os.path.join(REPO, "data", "stage2", "train_features.csv")
BAD_SPANS_CSV = os.path.join(REPO, "data", "stage2", "bad_spans.csv")
A4_DIR = os.path.join(HERE, "models", "su_picker")

CL = ["eq", "px", "su"]
FEATURES = ["q_eq_mean", "q_eq_vote", "q_px_mean", "q_px_vote", "q_su_mean", "q_su_vote", "q_eq_top3", "q_px_top3",
            "q_su_top3", "top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det", "nS", "nE", "nP", "ps_share",
            "sp_med", "p_slowness", "p_corr"]
T_OFF = 25                         # s: the association's event time t (median detection peak) runs this far after the onset
SUMMIT = (46.853, -121.760)
SR, WIN_PRE, WIN_POST = 100, 60, 120          # picker input: counts, 100 Hz, onset - 60 s .. + 120 s
PRE, POST, FS = ec.PRE, ec.POST, ec.FS        # QuakeXNet input: velocity, 50 Hz, onset - 110 s .. + 170 s
STARTS, RMS_S, BAND_PREF = ec.STARTS, 2, "HEB"
NEAR_KM, PTH = 15, 0.5
EDGE = 1000                                   # a4 stitching: samples dropped at inner window edges
STATIONS = {   # net.sta: (lat, lon, elev m), every UW/CC station within 22 km of the summit (IRIS, 2026-10-29)
    "CC.ARAT": (46.789, -121.853, 1822), "CC.COPP": (46.798, -121.8287, 1895), "CC.CRBN": (46.9882, -121.961, 500),
    "CC.GNOB": (46.7941, -121.9144, 1659), "CC.GOBB": (46.7941, -121.9144, 1659), "CC.GTWY": (46.7402, -121.917, 617),
    "CC.KAUT": (46.7303, -121.8574, 689), "CC.MILD": (46.8081, -121.7757, 2016), "CC.OBSR": (46.8997, -121.8153, 2382),
    "CC.OPCH": (46.7313, -121.5713, 593), "CC.PANH": (46.859, -121.6426, 2086), "CC.PARA": (46.7864, -121.7422, 1651),
    "CC.PR01": (46.9101, -122.0376, 648), "CC.PR03": (46.9034, -122.0327, 523), "CC.PR04": (46.9298, -121.9886, 908),
    "CC.PR05": (46.8417, -121.9489, 1553), "CC.RUSH": (46.9031, -121.9442, 1235), "CC.SIFT": (46.8668, -121.9533, 732),
    "CC.TABR": (46.8043, -121.8495, 1278), "CC.TAVI": (46.7957, -121.8842, 1055), "CC.VOIT": (46.9664, -121.9833, 977),
    "CC.WOW": (46.78, -121.8851, 875), "UW.FMW": (46.9419, -121.6715, 1897), "UW.LO2": (46.7506, -121.8096, 853),
    "UW.LON": (46.7506, -121.8096, 853), "UW.RCM": (46.8356, -121.7332, 3077), "UW.RCS": (46.8708, -121.7323, 2877),
    "UW.RER": (46.8186, -121.8425, 1751), "UW.RVC": (46.9441, -121.9742, 1000), "UW.STAR": (46.8508, -121.793, 3365),
}
STATIONS16 = ["UW.STAR", "UW.RCM", "UW.RCS", "CC.OBSR", "UW.RER", "CC.PANH", "UW.LON", "UW.FMW", "CC.MILD", "CC.PARA",
              "CC.COPP", "CC.PR05", "CC.RUSH", "CC.PR04", "CC.OPCH", "CC.LONR"]
# CC.LONR has no entry above, as in the catalog run: its rows get no distance (NaN) in the distance features.


def km(la, lo, la0=SUMMIT[0], lo0=SUMMIT[1]):
    return 111.2 * np.hypot(np.asarray(la) - la0, (np.asarray(lo) - lo0) * np.cos(np.radians(la0)))


NEAR = [k for k, v in STATIONS.items() if km(v[0], v[1]) <= NEAR_KM]


def bad_spans():
    """Station periods left out of the features (dead, broken or noisy; the catalog's station QC), [start, end) UTC."""
    b = pd.read_csv(BAD_SPANS_CSV)
    return [(r.station, pd.Timestamp(r.start, tz="UTC"), pd.Timestamp(r.end, tz="UTC")) for r in b.itertuples()]


# ── waveforms ─────────────────────────────────────────────────────────────────
PNWSTORE_END = 2022                # the catalog read data to the end of 2022 from the UW archive, later years from IRIS


def fetch(client, net, sta, t):
    """Raw ?H? stream of one station from onset - PRE - 20 to onset + POST + 20, cut the way the catalog cut it.
    The first sample sets the phase of the 100 -> 50 Hz decimation, and one sample more or less moves the peak velocity
    (amp) by up to ~30%. To 2022 the catalog read the UW archive, which keeps the sample nearest to each end
    (obspy's default trim); from 2023 it read IRIS, which keeps only samples inside the window. Both are reproduced."""
    a, b = t - PRE - 20, t + POST + 20
    try:
        st = client.get_waveforms(net, sta, "*", "?H?", a - 1, b + 1)
    except Exception:
        return obspy.Stream()
    return st.trim(a, b) if t.year <= PNWSTORE_END else st.trim(a, b, nearest_sample=False)


def station_arrays(st, t):
    """(counts (3, 18000) float32 ZNE 100 Hz from t - WIN_PRE, velocity (3, 14000) float16 ENZ 50 Hz from t - PRE
    scaled to peak 1, the scale in m/s), or None without Z data."""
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
            tr = ec.decimate(tr.copy()); tr.detrend("demean")
            tr.trim(t - PRE, t + POST, pad=True, fill_value=0)
            v[k, :min(nv, len(tr.data))] = tr.data[:nv]
    except Exception:
        pass
    m = np.abs(v).max()
    return x, (v / (m + 1e-30)).astype(np.float16), m


def read_events(events, stations=STATIONS16, client=None, workers=8):
    """{event id: dict(data, vel, amp, stations)} for a DataFrame with columns id and onset (UTC)."""
    from obspy.clients.fdsn import Client
    client = client or Client("IRIS", timeout=120)
    jobs = [(r.id, s, ec.utc(r.onset)) for r in events.itertuples() for s in stations]

    def one(j):
        eid, s, t = j
        return eid, s, station_arrays(fetch(client, *s.split("."), t), t)
    out = {e: dict(data=[], vel=[], amp=[], stations=[]) for e in events.id}
    with ThreadPoolExecutor(workers) as p:
        for eid, s, r in p.map(one, jobs):
            if r is not None:
                z = out[eid]; z["data"].append(r[0]); z["vel"].append(r[1]); z["amp"].append(r[2]); z["stations"].append(s)
    return out


# ── QuakeXNet per station ─────────────────────────────────────────────────────
def qxn_event(eid, z, model, prep):
    """Rows (id, station, amp, snr_db, p_eq, p_px, p_no, p_su) for one event: the most event-like window per station."""
    SOS = ss.butter(4, [1, 20], "bandpass", fs=FS, output="sos")
    vel, amp = np.array(z["vel"]), np.array(z["amp"])
    ok = np.abs(vel[:, 2].astype(np.float32)).max(1) > 0 if len(z["stations"]) else np.zeros(0, bool)
    if not ok.any():
        return []
    vz = vel[ok, 2].astype(np.float64) * amp[ok, None]
    e2 = ss.sosfiltfilt(SOS, vz, axis=-1) ** 2                          # Z 1-20 Hz, m/s
    sig = np.sqrt(e2[:, (PRE - 20) * FS:(PRE + 60) * FS].max(1))
    rms = np.sqrt(np.maximum(uniform_filter1d(e2, RMS_S * FS, axis=-1), 0))
    snr = rms[:, (PRE - 20) * FS:(PRE + 60) * FS].max(1) / (np.median(rms[:, (PRE - 100) * FS:(PRE - 30) * FS], 1) + 1e-30)
    q, _ = ec.best_window(ec.classify_windows(model, prep, vel[ok].astype(np.float32)))
    return [dict(id=eid, station=ns, amp=a, snr_db=round(float(sn), 1), **{f"p_{c}": round(float(pr[i]), 4) for i, c in enumerate(ec.CLASSES)})
            for ns, a, sn, pr in zip(np.asarray(z["stations"])[ok], sig, 20 * np.log10(snr + 1e-30), q)]


# ── phase pickers ─────────────────────────────────────────────────────────────
def window_starts(n, win, stride, offset=0):
    return sorted(set([0] + list(range(offset, max(n - win, 0) + 1, stride)) + [max(n - win, 0)]))


class Pickers:
    """a4 (3 seeds, stitched windows) and PhaseNet stead / volpick, batched over every event-station."""

    def __init__(self, device=None):
        import seisbench.models as sbm
        from su_picker import SuSpecPicker
        self.dev = device or ec.default_device()
        self.a4 = []
        for s in range(3):
            p = os.path.join(A4_DIR, f"a4_s{s}", "best")
            args = json.load(open(p + ".json"))["model_args"]
            m = SuSpecPicker(**{k: v for k, v in args.items() if k not in ("filter_args", "filter_kwargs")})
            m.load_state_dict(torch.load(p + ".pt", map_location="cpu"))
            self.a4.append(m.to(self.dev).eval())
        self.pn = {k: sbm.PhaseNet.from_pretrained(k).to(self.dev).eval() for k in ["stead", "volpick"]}

    def a4_probs(self, X, win=12000, stride=1500, chunk=256):
        """Per trace, the max over time (and its sample) of the 3-seed mean (P, E) probability."""
        T, _, n = X.shape
        starts = window_starts(n, win, stride, 0)
        mx, am = np.zeros((T, 2)), np.zeros((T, 2), int)
        with torch.no_grad():
            for c0 in range(0, T, chunk):
                x = torch.from_numpy(X[c0:c0 + chunk]).to(self.dev, torch.float64)
                w = torch.stack([x[:, :, s:s + win] for s in starts], 1)
                w = w - w.mean(-1, keepdim=True)
                w = w / (w.std(-1, keepdim=True, unbiased=False) + 1e-10)
                wt = w.reshape(-1, 3, win).float()
                acc = torch.zeros((len(x), 2, n), dtype=torch.float64, device=self.dev)
                for m in self.a4:
                    p = torch.softmax(m(wt, logits=True), 1)[:, [0, 2]].double().reshape(len(x), len(starts), 2, win)
                    o = torch.zeros_like(acc)
                    for j, s in enumerate(starts):
                        lo = 0 if s == 0 else EDGE
                        hi = win if s + win >= n else win - EDGE
                        o[:, :, s + lo:s + hi] = torch.maximum(o[:, :, s + lo:s + hi], p[:, j, :, lo:hi])
                    acc += o
                v, i = (acc / len(self.a4)).max(-1)
                mx[c0:c0 + chunk], am[c0:c0 + chunk] = v.cpu().numpy(), i.cpu().numpy()
        return mx, am

    def phasenet(self, X, t0s):
        """{model: (T, 4) array of max P, its time, max S, its time}; times in s after each trace's start."""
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

    def picks(self, events, waves):
        """picks rows: id, station, a4_P/_t, a4_E/_t, stead_P/_t/_S/_t, volpick_P/_t/_S/_t (s after onset - WIN_PRE)."""
        ids = [(r.id, ns, ec.utc(r.onset) - WIN_PRE) for r in events.itertuples() for ns in waves[r.id]["stations"]]
        if not ids:
            return pd.DataFrame()
        X = np.stack([x for r in events.itertuples() for x in waves[r.id]["data"]])
        amx, aam = self.a4_probs(X)
        pn = self.phasenet(X, [i[2] for i in ids])
        rows = []
        for j, (eid, ns, _) in enumerate(ids):
            r = dict(id=eid, station=ns)
            for c, name in enumerate(["a4_P", "a4_E"]):
                r[name], r[name + "_t"] = float(amx[j, c]), aam[j, c] / SR
            for k, v in pn.items():
                r[f"{k}_P"], r[f"{k}_P_t"], r[f"{k}_S"], r[f"{k}_S_t"] = v[j]
            rows.append(r)
        return pd.DataFrame(rows)


# ── event features and the classifier ─────────────────────────────────────────
def theil(x, y):
    """Robust slope and Pearson r of y on x."""
    if len(x) < 4 or np.ptp(x) == 0:
        return np.nan, np.nan
    i, j = np.triu_indices(len(x), 1)
    d = x[j] - x[i]
    k = d != 0
    return float(np.median((y[j] - y[i])[k] / d[k])), float(np.corrcoef(x, y)[0, 1])


def features(events, q, pk, keep=STATIONS16):
    """One row of FEATURES per event, from qxn rows q and picks rows pk (stations in `keep`, bad spans removed)."""
    q = q[q.station.isin(keep)]
    qt = pd.to_datetime(q.id.map(events.set_index("id").onset), utc=True, format="ISO8601")
    bad = np.zeros(len(q), bool)
    for s, t0, t1 in bad_spans():
        bad |= ((q.station == s) & (qt >= t0) & (qt < t1)).to_numpy()
    q = q[~bad]
    pk = pk.copy()
    for c in ["volpick_P", "volpick_S", "stead_P", "stead_S", "a4_P", "a4_E"]:
        pk[c + "w"] = pk[c].where(pk[c + "_t"].between(WIN_PRE - 20, WIN_PRE + 40), 0.0)
    m = q.merge(pk, on=["id", "station"], how="left")
    sl = pd.DataFrame(STATIONS, index=["la", "lo", "el"]).T
    m = m.join(sl, on="station")
    m["d_summit"] = km(m.la, m.lo)
    rows = []
    for i, x in m.groupby("id"):
        d = dict(id=i, n_sta=len(x), n_snr10=int((x.snr_db >= 10).sum()))
        det = x[((1 - x.p_no) >= 0.5) & (x.snr_db >= 6)]
        d["n_det"] = len(det)
        for c in CL:
            d[f"q_{c}_mean"] = det[f"p_{c}"].mean() if len(det) else np.nan
            d[f"q_{c}_vote"] = (det[["p_eq", "p_px", "p_su"]].idxmax(1) == f"p_{c}").mean() if len(det) else np.nan
        top = x.nlargest(3, "amp")
        for c in CL:
            d[f"q_{c}_top3"] = top[f"p_{c}"].mean()
        d["top_d_summit"] = float(np.average(top.d_summit, weights=top.amp))
        ref = x.loc[x.amp.idxmax()]
        dd = km(x.la, x.lo, ref.la, ref.lo)
        la = np.log10(x.amp.to_numpy() + 1e-30)
        d["amp_decay"], d["amp_corr"] = theil(dd, la - la.max())
        g = x[x.volpick_Pw >= 0.3]
        d["p_slowness"], d["p_corr"] = theil(km(g.la, g.lo, ref.la, ref.lo), g.volpick_P_t.to_numpy()) if len(g) else (np.nan, np.nan)
        near = x[x.station.isin(NEAR)]
        d["nS"], d["nE"], d["nP"] = (near.volpick_Sw >= PTH).sum(), (near.a4_Ew >= PTH).sum(), (x.a4_Pw >= 0.5).sum()
        d["ps_share"] = ((x.stead_Pw >= 0.3) & (x.stead_Sw >= 0.3)).mean()
        sp = (x.volpick_S_t - x.volpick_P_t)[(x.volpick_Pw >= 0.3) & (x.volpick_Sw >= 0.3)]
        d["sp_med"] = sp[sp.between(0.2, 15)].median()
        rows.append(d)
    return pd.DataFrame(rows)


def classifier(train_csv=TRAIN_CSV):
    """The production stage-2 classifier, fitted on the shipped training features."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from threadpoolctl import threadpool_limits
    tr = pd.read_csv(train_csv, float_precision="round_trip")
    y = tr.cls.map(CL.index)
    with threadpool_limits(1):          # with torch loaded, scikit-learn's OpenMP threads can stall; one thread takes ~1 s
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(
            tr[FEATURES], y, sample_weight=1 / y.map(y.value_counts()))


def label(f, clf):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(1):
        p = clf.predict_proba(f[FEATURES])
    return f[["id", "n_sta"]].assign(label=np.array(CL)[p.argmax(1)], **{f"p_{c}": p[:, i].round(4) for i, c in enumerate(CL)})


def run(events, model=None, prep=None, pickers=None, clf=None, workers=8):
    """events: DataFrame with id and onset. Returns (labels, features, qxn rows, picks rows)."""
    if model is None:
        model, prep = ec.load("v13")
    pickers, clf = pickers or Pickers(), clf or classifier()
    waves = read_events(events, workers=workers)
    q = pd.DataFrame([r for e in events.id for r in qxn_event(e, waves[e], model, prep)])
    pk = pickers.picks(events, waves)
    if not len(q) or not len(pk):
        return pd.DataFrame(), pd.DataFrame(), q, pk
    f = features(events, q, pk)
    lab = events[["id", "onset"]].merge(label(f, clf), on="id")
    return lab, f, q, pk


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--events", required=True, help="CSV with one row per event (associate_catalog.py events.csv or your own)")
    ap.add_argument("--id_col", default="event_id")
    ap.add_argument("--onset_col", default=None, help="column with the onset (UTC); default: t - 25 s from the t column")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8, help="parallel IRIS requests")
    ap.add_argument("--chunk", type=int, default=200, help="events per batch")
    a = ap.parse_args()
    e = pd.read_csv(a.events)
    on = pd.to_datetime(e[a.onset_col], utc=True, format="ISO8601") if a.onset_col else \
        pd.to_datetime(e.t, utc=True, format="ISO8601") - pd.Timedelta(T_OFF, "s")
    ev = pd.DataFrame(dict(id=e[a.id_col].astype(str), onset=on.astype(str)))
    os.makedirs(a.out, exist_ok=True)
    model, prep = ec.load("v13")
    pickers, clf = Pickers(), classifier()
    out = [[], [], [], []]
    for i in range(0, len(ev), a.chunk):
        res = run(ev.iloc[i:i + a.chunk], model, prep, pickers, clf, a.workers)
        for k, r in enumerate(res):
            out[k].append(r)
        print(f"{min(i + a.chunk, len(ev))}/{len(ev)} events", flush=True)
    for name, parts in zip(["labels", "features", "qxn", "picks"], out):
        pd.concat(parts, ignore_index=True).to_csv(os.path.join(a.out, f"{name}.csv"), index=False)
    lab = pd.concat(out[0], ignore_index=True)
    print(f"{len(lab)} of {len(ev)} events labelled: {lab.label.value_counts().to_dict() if len(lab) else {}} -> {a.out}")


if __name__ == "__main__":
    main()
