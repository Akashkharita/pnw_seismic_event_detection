"""Event classification with QuakeXNet, the way the Rainier catalog's stage 2 runs it, plus a small fine-tuning helper.

For one station and one onset (P or first-arrival time) the station's waveform is converted to ground velocity, low-passed
and decimated to 50 Hz, and seven 100 s windows starting 40, 30, ..., 0, -10, -20 s before the onset are classified.
The window with the lowest noise probability ("most event-like") gives the station's probabilities for
eq (earthquake), px (explosion), no (noise) and su (surface event). This is event_net.qxn_event of the catalog
pipeline (src/retrain), restated without its pnwstore and on-disk dependencies.

Models (src/models/quakexnet):
  v13  base.pt.v13  latest model. Trained on ground velocity with the onset anywhere from 30 s before to 90 s into the
                    window, with noise burial; used for the event-level labels of the Rainier catalog (stage 2).
  v3   base.pt.v3   earlier model, trained on raw counts; used as the continuous detector (stage 1) of the catalog.

    from event_classifier import load, fetch_iris, station_velocity, classify_station
    model, prep = load("v13")
    st = fetch_iris("UW", "RCM", onset)
    p = classify_station(model, prep, st, onset)            # {"eq":..., "px":..., "no":..., "su":..., "start_s":...}
"""
import os
import json

import numpy as np
import scipy.signal as ss
import torch
import obspy
from obspy import UTCDateTime

from load_model import load_quakexnet
from daily_detection_gpu import BatchFiltFilt, clean_stream
from response import to_velocity

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(HERE, "models", "quakexnet")
MODELS = {"v13": os.path.join(MODEL_DIR, "base.pt.v13"), "v3": os.path.join(MODEL_DIR, "base.pt.v3")}
VELOCITY = {"v13": True, "v3": False}             # v6 onward were trained on ground velocity, v3 on counts
CLASSES = ["eq", "px", "no", "su"]                # model output order
FS, WIN = 50, 5000                                # 50 Hz, 100 s window
PRE, POST = 110, 170                              # seconds kept before / after the onset
STARTS = np.arange(-40, 21, 10)                   # window starts relative to the onset, s
BAND_PREF = "HEB"                                 # HH, then EH, then BH


def utc(t):
    """UTCDateTime from a UTCDateTime, ISO string (with or without time zone) or pandas Timestamp."""
    if isinstance(t, UTCDateTime):
        return t
    import pandas as pd
    return UTCDateTime(pd.Timestamp(t).tz_localize(None).isoformat() if pd.Timestamp(t).tzinfo is None
                       else pd.Timestamp(t).tz_convert("UTC").tz_localize(None).isoformat())


def default_device():
    return "cuda" if torch.cuda.is_available() else "cpu"


class Prep:
    """The detector's preprocessing (daily_detection_gpu.GPUDetector.preprocess) for a (B, 3, 5000) batch: detrend,
    Tukey taper, 1-20 Hz Butterworth filtfilt, scale by the std of |x|, spectrogram, min-max normalisation."""

    def __init__(self, model, device):
        self.m = model
        b, a = ss.butter(4, [1 / 25, 20 / 25], btype="band")
        self.bp = BatchFiltFilt(b, a, WIN, device=device, dtype=torch.float64)
        self.taper = torch.tensor(ss.windows.tukey(WIN, alpha=0.1), dtype=torch.float32, device=device)
        t = torch.arange(WIN, dtype=torch.float32, device=device)
        self.t, self.tm, self.tvar = t, t.mean(), ((t - t.mean()) ** 2).sum()

    def __call__(self, w):
        slope = (w * (self.t - self.tm)).sum(-1, keepdim=True) / self.tvar
        icpt = w.mean(-1, keepdim=True) - slope * self.tm
        w = (w - (slope * self.t + icpt)) * self.taper
        w = self.bp(w.double()).float()
        std = torch.std(torch.abs(w.reshape(w.shape[0], -1)), dim=1).view(-1, 1, 1)
        spec = self.m.compute_spectrogram(w / (std + 1e-10), fs=FS, nperseg=256, overlap=0.5)[0]
        return self.m.normalize_spectrogram_minmax(spec)


def load(version="v13", device=None, weights=None):
    """(model, prep) for a shipped version ("v13", "v3") or, with weights=path, a fine-tuned state_dict."""
    device = device or default_device()
    model = load_quakexnet(weights or MODELS[version], device=device)
    model.version = version
    model.velocity = VELOCITY[version]
    return model.eval(), Prep(model, device)


def fetch_iris(net, sta, onset, client=None, channel="?H?"):
    """Raw ?H? stream from onset - PRE - 20 s to onset + POST + 20 s from IRIS FDSN (empty Stream if none)."""
    from obspy.clients.fdsn import Client
    client = client or Client("IRIS", timeout=120)
    t = utc(onset)
    try:
        return client.get_waveforms(net, sta, "*", channel, t - PRE - 20, t + POST + 20)
    except Exception:
        return obspy.Stream()


def decimate(tr):
    """100 Hz (resampled first if needed) -> zero-phase 25 Hz low-pass -> 50 Hz, as the training set was built."""
    if tr.stats.sampling_rate != 100:
        tr.resample(100.0)
    tr.filter("lowpass", freq=25, corners=4, zerophase=True)
    tr.data = tr.data[::2]
    tr.stats.sampling_rate = FS
    return tr


def station_velocity(st, onset, velocity=True):
    """(3, (PRE + POST) * FS) float32 array, components E, N, Z, from onset - PRE, scaled to peak 1; None without Z.
    velocity=False keeps counts (for v3)."""
    t = utc(onset)
    bands = [c for c in BAND_PREF if st.select(channel=c + "HZ")]
    if not bands:
        return None
    st = clean_stream(st.select(channel=bands[0] + "H?").copy())
    if velocity:
        to_velocity(st)
    n = (PRE + POST) * FS
    v = np.zeros((3, n), np.float32)
    for tr in st:
        k = {"E": 0, "2": 0, "N": 1, "1": 1, "Z": 2}.get(tr.stats.channel[-1])
        if k is None:
            continue
        tr = decimate(tr.copy()); tr.detrend("demean")
        tr.trim(t - PRE, t + POST, pad=True, fill_value=0)
        v[k, :min(n, len(tr.data))] = tr.data[:n]
    if not np.abs(v[2]).max() > 0:
        return None
    return v / (np.abs(v).max() + 1e-30)


@torch.no_grad()
def classify_windows(model, prep, V):
    """V: (S, 3, (PRE + POST) * FS) -> (len(STARTS), S, 4) softmax probabilities, one row per window start."""
    dev = prep.t.device
    X = torch.tensor(np.asarray(V, np.float32), device=dev)
    W = torch.cat([X[:, :, int((PRE + s) * FS):int((PRE + s) * FS) + WIN] for s in STARTS])
    return torch.softmax(model(prep(W)), -1).cpu().numpy().reshape(len(STARTS), len(V), 4)


def best_window(q):
    """(len(STARTS), S, 4) -> (S, 4) probabilities of each station's most event-like window, and its start (s)."""
    i = (1 - q[:, :, CLASSES.index("no")]).argmax(0)
    return q[i, np.arange(q.shape[1])], STARTS[i]


def classify_station(model, prep, st, onset):
    """Probabilities of one station's stream around one onset, or None when the station has no usable Z data."""
    v = station_velocity(st, onset, velocity=model.velocity)
    if v is None:
        return None
    p, s = best_window(classify_windows(model, prep, v[None]))
    return dict(zip(CLASSES, [round(float(x), 4) for x in p[0]]), start_s=int(s[0]))


def finetune(model, prep, V, y, epochs=5, steps=20, bs=32, lr=1e-4, seed=0, onset_range=(5, 60)):
    """Fine-tune in place on velocity traces V (N, 3, (PRE + POST) * FS) with labels y (class names eq / px / su).
    Each step draws a class-balanced batch: event windows put the onset U(onset_range) s into the window; noise
    windows are cut from the first 10 s of pre-onset data (the window ends before the onset). Returns losses."""
    dev = prep.t.device
    rng = np.random.default_rng(seed)
    X = torch.tensor(np.asarray(V, np.float32), device=dev)
    lab = np.array([CLASSES.index(c) for c in y])
    groups = {k: np.where(lab == k)[0] for k in np.unique(lab)}
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    model.train()
    losses = []
    for ep in range(epochs):
        tot = 0.0
        for _ in range(steps):
            rows, starts, ys = [], [], []
            per = bs // (len(groups) + 1)
            for k, idx in groups.items():
                for i in rng.choice(idx, per):
                    rows.append(i); ys.append(k)
                    starts.append(int((PRE - rng.uniform(*onset_range)) * FS))
            for i in rng.integers(0, len(X), per):                                  # noise: pre-onset only
                rows.append(i); ys.append(CLASSES.index("no")); starts.append(int(rng.uniform(0, (PRE - 100) * FS)))
            W = torch.stack([X[r, :, s:s + WIN] for r, s in zip(rows, starts)])
            loss = torch.nn.functional.cross_entropy(model(prep(W)), torch.tensor(ys, device=dev))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += float(loss)
        losses.append(tot / steps)
    model.eval()
    return losses


def save(model, path, note=""):
    """Save a fine-tuned state_dict and a small JSON next to it (base version, velocity input, note)."""
    torch.save(model.state_dict(), path)
    json.dump(dict(base=getattr(model, "version", ""), velocity=bool(getattr(model, "velocity", True)), classes=CLASSES,
                   note=note), open(os.path.splitext(path)[0] + ".json", "w"), indent=1)
