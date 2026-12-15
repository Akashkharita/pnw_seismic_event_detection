"""Retrain QuakeXNet with the onset anywhere in the window.

Each training example is cut on the fly from a 280 s trace (build_dataset.py, esec_onsets.py) so the onset sits
U(-30, 90) s into the 100 s window. Below 0 the window holds coda only; such a window keeps its event label only
if its peak 1 s envelope is at least CODA_DB above the trace's pre-onset noise, otherwise it is labelled noise.
Noise examples are half PNWML noise traces and half pre-onset stretches of event traces.
Preprocessing is the detector's (daily_detection_gpu.GPUDetector.preprocess). Batches are class-balanced.

Noise burial (--bury, v5): with probability --bury each event window gets real PNWML noise added so the event's
peak 1 s envelope sits U(BURY_LO, own SNR) dB above the new noise floor; coda windows are relabelled against that
floor. In v4 su was much louder than px in training (median 31 vs 24 dB), and the model learned "weak = px".

Split, by event: test = onset year 2021-2022; val = 15% of the remaining events (hash of event_id); train = rest.
Noise traces follow the same rule on their start time.

Station shortcut (v7): su sits on 121 stations (top 10 hold 68%), px on 455 (347 of them px-only), so the model can
learn "this station -> class". --val stations holds out 15% of stations (hash of station; Rainier stations always
stay in train, they are the target) so validation scores unseen stations. --sta_alpha a draws each class's traces
with weight n_station,class^-a (0 = per trace as before, 1 = every station equal).

Step 3 (v8 onward): --rnoise_share p draws that share of noise (noise examples and burial noise) from real Rainier
station noise (rainier_noise.py, rainier_noise.h5 in --data) instead of PNWML. --site_db d multiplies half of the
event windows by a random smooth spectral gain (a tilt and one bump over log frequency, at most d dB), the same on
all three components, so a station's site response is not a class cue.

Input fix (v14): --logspec feeds the spectrogram in dB (60 dB range) instead of the linear PSD scaled to [0, 1];
models trained this way carry "logspec": true in config.json, which event_net.load_qxn reads.

Step 4 (v12): three augmentations aimed at the su->px shortcuts, all off by default.
--snr_match: buried event windows get a target SNR U(BURY_LO, SNR_HI) drawn the same way for every class (capped at
the event's own SNR), instead of U(BURY_LO, own SNR); su is louder than px in training, so the old draw still left su
rarer at low SNR. --comp_drop p: after burial, every window (events and noise alike) loses E/N with probability p;
otherwise E/N are randomly rotated about Z, so the component count and orientation carry no class information.
--cons l: each event window is seen twice (two independent augmentations, the second always buried) and l times the
KL from the first view's (detached) prediction to the second's is added wherever both views keep the same label, so
the noise level must not change the class.

Data: a folder with events.h5/.csv, esec.h5/.csv, summit_su.h5/.csv, noise.h5/.csv (format in DATASET.md). The v13 set is
shared separately (about 5.8 GB); the scripts that built it read UW-internal storage and are not part of this repo.

Reproduce v13 (the defaults are v13's settings, see models/quakexnet/train_config.v13.json); needs a CUDA GPU:
    cd src && python train_quakexnet.py --data /path/to/quakexnet_v13_data --out ../outputs/retrain_v13
Writes best.pt (state_dict; load with event_classifier.load("v13", weights=...) or load_model.load_quakexnet(path)),
log.csv (one row per epoch) and config.json into --out.
"""
import os, sys, json, argparse, hashlib, time
import numpy as np, pandas as pd, h5py, torch, torch.nn.functional as F
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from daily_detection_gpu import BatchFiltFilt
from load_model import load_quakexnet

FS, WIN, ONSET = 50, 5000, 5500                     # 50 Hz, 100 s window, onset at 110 s in the stored trace
CLS = ["eq", "px", "no", "su"]                      # model output order
O_LO, O_HI, CODA_DB = -30, 90, 10.0
BURY_LO = 5.0                                       # dB, lowest event SNR after burial
SNR_HI = 30.0                                       # dB, top of the class-matched burial SNR (--snr_match)
LOG_DR = 60.0                                       # dB of dynamic range kept by --logspec (v14)


RAINIER = {"RCM", "RCS", "STAR", "OBSR", "PR04", "PR05", "PARA", "LON", "LO2", "GTWY", "SIFT", "CRBN", "FMW", "RER",
           "UWFH", "PANH", "VALT", "ARAT", "EMER", "TABR", "TAHO", "WOW", "LEAR", "MILK"}


def split_of(key, year):
    if year >= 2021:
        return "test"
    return "val" if int(hashlib.md5(str(key).encode()).hexdigest(), 16) % 100 < 15 else "train"


def sta_heldout(sta):
    """Station-held-out validation: 15% of stations by hash, never a Rainier station."""
    return sta.split(".")[-1] not in RAINIER and int(hashlib.md5(("sta" + sta).encode()).hexdigest(), 16) % 100 < 15


def load(data, val="events"):
    ev = pd.read_csv(os.path.join(data, "events.csv"))
    with h5py.File(os.path.join(data, "events.h5")) as f:
        X, env = f["X"][:], f["env"][:]
    ev["valid_lo"], ev["valid_hi"] = 0, X.shape[-1]
    if os.path.exists(os.path.join(data, "esec.h5")):
        es = pd.read_csv(os.path.join(data, "esec.csv"))
        with h5py.File(os.path.join(data, "esec.h5")) as f:
            X = np.concatenate([X, f["X"][:]]); env = np.concatenate([env, f["env"][:]])
        ev = pd.concat([ev, es], ignore_index=True)
    if os.path.exists(os.path.join(data, "summit_su.h5")):                  # curated short summit su (summit_su.py), v13
        ss_ = pd.read_csv(os.path.join(data, "summit_su.csv"))
        with h5py.File(os.path.join(data, "summit_su.h5")) as f:
            X = np.concatenate([X, f["X"][:]]); env = np.concatenate([env, f["env"][:]])
        ev = pd.concat([ev, ss_], ignore_index=True)
    ev["year"] = pd.to_datetime(ev.onset, utc=True, format="mixed").dt.year
    ev["sta"] = [f"{n}.{s}" if isinstance(n, str) else f"ESEC.{e}" for n, s, e in
                 ev.reindex(columns=["station_network_code", "station_code", "station"]).itertuples(index=False)]
    ev["split"] = [split_of(e, y) for e, y in zip(ev.event_id, ev.year)]
    if val == "stations":                                     # test stays by year; val/train by station
        ho = np.array([sta_heldout(s) for s in ev.sta])
        ev.loc[(ev.split != "test") & ho, "split"] = "val"
        ev.loc[(ev.split != "test") & ~ho, "split"] = "train"
    # pre-onset noise level from the 1 s envelope (real samples only, ending 5 s before the onset)
    lo = (ev.valid_lo.to_numpy() // FS).astype(int)
    ev["noise_ms"] = [np.median(env[i, lo[i]:ONSET // FS - 5]) if ONSET // FS - 5 - lo[i] >= 10 else np.nan
                      for i in range(len(ev))]
    nz = pd.read_csv(os.path.join(data, "noise.csv"))
    with h5py.File(os.path.join(data, "noise.h5")) as f:
        N = f["X"][:]
    nz["rainier"] = False
    if os.path.exists(os.path.join(data, "rainier_noise.h5")):
        rn = pd.read_csv(os.path.join(data, "rainier_noise.csv")); rn["rainier"] = True
        with h5py.File(os.path.join(data, "rainier_noise.h5")) as f:
            N = np.concatenate([N, f["X"][:]])
        nz = pd.concat([nz, rn], ignore_index=True)
    nz["split"] = [split_of(r.trace_start_time, int(r.trace_start_time[:4])) for r in nz.itertuples()]
    return ev, X, env, nz, N


class Prep:
    """GPUDetector.preprocess, without the detector. logspec (v14): the spectrogram in dB, clipped LOG_DR dB below
    each trace's peak and scaled to [0, 1], instead of the linear PSD min-max (which shows mainly the single loudest
    time-frequency spot; at LO2 often the 1.8 Hz hum, not the event). All-zero traces stay 0."""
    def __init__(self, model, dev, logspec=False):
        self.m, self.logspec = model, logspec
        b, a = ss.butter(4, [1 / 25, 20 / 25], btype="band")
        self.bp = BatchFiltFilt(b, a, WIN, device=dev, dtype=torch.float64)
        self.taper = torch.tensor(ss.windows.tukey(WIN, alpha=0.1), dtype=torch.float32, device=dev)
        t = torch.arange(WIN, dtype=torch.float32, device=dev)
        self.t, self.tm, self.tvar = t, t.mean(), ((t - t.mean()) ** 2).sum()

    def __call__(self, w):
        slope = (w * (self.t - self.tm)).sum(-1, keepdim=True) / self.tvar
        icpt = w.mean(-1, keepdim=True) - slope * self.tm
        w = (w - (slope * self.t + icpt)) * self.taper
        w = self.bp(w.double()).float()
        std = torch.std(torch.abs(w.reshape(w.shape[0], -1)), dim=1).view(-1, 1, 1)
        spec = self.m.compute_spectrogram(w / (std + 1e-10), fs=FS, nperseg=256, overlap=0.5)[0]
        if not self.logspec:
            return self.m.normalize_spectrogram_minmax(spec)
        top = spec.amax(dim=(-2, -1), keepdim=True)
        L = 10 * torch.log10(spec + 1e-30)
        floor = 10 * torch.log10(top + 1e-30) - LOG_DR
        return ((torch.maximum(L, floor) - floor) / LOG_DR) * (top > 1e-20)


class Sampler:
    def __init__(self, ev, X, env, nz, N, split, dev, seed, sta_alpha=0.0, rnoise_share=0.0, site_db=0.0,
                 snr_match=False, comp_drop=0.0):
        self.rng = np.random.default_rng(seed)
        self.dev = dev
        m = (ev.split == split).to_numpy() & ev.noise_ms.notna().to_numpy()
        self.idx = {c: np.where(m & (ev.cls == c).to_numpy())[0] for c in ["eq", "px", "su"]}
        self.w = {}                                               # per-class draw CDF, weights n_station^-sta_alpha
        for c, ix in self.idx.items():
            n = ev.sta.iloc[ix].map(ev.sta.iloc[ix].value_counts()).to_numpy(float)
            self.w[c] = np.cumsum(n ** -sta_alpha) / (n ** -sta_alpha).sum()
        self.X = torch.tensor(X, device=dev)                      # float16 on the GPU
        self.env, self.noise = env, ev.noise_ms.to_numpy()
        self.lo, self.hi = ev.valid_lo.to_numpy(), ev.valid_hi.to_numpy()
        self.nidx = np.where((nz.split == split).to_numpy() & ~nz.rainier.to_numpy())[0]    # PNWML noise
        self.ridx = np.where((nz.split == split).to_numpy() & nz.rainier.to_numpy())[0]     # Rainier noise
        self.rshare = rnoise_share if len(self.ridx) else 0.0
        self.site_db = site_db
        self.snr_match, self.comp_drop = snr_match, comp_drop
        f = torch.fft.rfftfreq(WIN, 1 / FS, device=dev)
        self.logf = torch.log(f.clamp(0.5, 25.0))
        self.N = torch.tensor(N, device=dev)
        self.ev_all = np.where(m)[0]
        self.peak = env[:, ONSET // FS:ONSET // FS + 60].max(1)  # event peak power, first 60 s after the onset
        b, a = ss.butter(4, [1 / 25, 20 / 25], btype="band")
        self.bp = BatchFiltFilt(b, a, WIN, device=dev, dtype=torch.float64)

    def noise_rows(self, n):
        """n noise trace rows: Rainier noise with probability rshare, else PNWML."""
        r = self.rng.random(n) < self.rshare
        return np.where(r, self.rng.choice(self.ridx, n) if self.rshare else 0, self.rng.choice(self.nidx, n))

    def site(self, w):
        """Random smooth spectral gain per window, at most site_db dB: a tilt over log f plus one Gaussian bump."""
        n = w.shape[0]
        u = lambda *s: torch.tensor(self.rng.uniform(*s, n), dtype=torch.float32, device=self.dev).view(-1, 1)
        lf, lo, hi = self.logf, np.log(0.5), np.log(25.0)
        z = (2 * lf - lo - hi) / (hi - lo)                        # -1 .. 1 over 0.5-25 Hz
        g = u(-1, 1) * z + u(-1, 1) * torch.exp(-((lf - u(np.log(1), np.log(20))) / u(0.3, 1.0)) ** 2)
        g = self.site_db * g / g.abs().amax(-1, keepdim=True).clamp(min=1.0)
        X = torch.fft.rfft(w, dim=-1) * (10 ** (g / 20)).unsqueeze(1)
        return torch.fft.irfft(X, n=WIN, dim=-1)

    def bury(self, w, rows, starts, y, snr_db):
        """Add noise (PNWML, or Rainier with probability rshare) to event windows w[j] so the event's peak sits
        snr_db[j] dB above the new noise floor. Coda-only windows whose peak falls below CODA_DB over the new floor
        become noise. Changes w and y in place."""
        nr = self.noise_rows(len(rows))
        ns = self.rng.integers(0, self.N.shape[-1] - WIN + 1, len(rows))
        nw = torch.stack([self.N[r, :, s:s + WIN] for r, s in zip(nr, ns)]).double()
        nw = nw - nw.mean(-1, keepdim=True)
        pn = (self.bp(nw)[:, 2] ** 2).mean(-1).cpu().numpy()      # Z 1-20 Hz mean square, as env
        floor = self.peak[rows] / 10 ** (snr_db / 10)             # wanted noise power
        g2 = np.clip(floor - self.noise[rows], 0, None) / (pn + 1e-30)
        w += (torch.tensor(np.sqrt(g2), device=self.dev).view(-1, 1, 1) * nw).float()
        for j, (i, s) in enumerate(zip(rows, starts)):
            if s > ONSET and y[j] != CLS.index("no"):              # coda only: recheck against the new floor
                pk = self.env[i, s // FS:(s + WIN) // FS].max()
                if 10 * np.log10(pk / max(floor[j], self.noise[i]) + 1e-30) < CODA_DB:
                    y[j] = CLS.index("no")

    def event_window(self, i, o):
        """Window with the onset at o s; returns (start, label_is_event) or None if it leaves the real samples."""
        s = ONSET - int(round(o * FS))
        if s < self.lo[i] or s + WIN > self.hi[i]:
            return None
        if o >= 0:
            return s, True
        pk = self.env[i, s // FS:(s + WIN) // FS].max()
        return s, bool(10 * np.log10(pk / (self.noise[i] + 1e-30)) >= CODA_DB)

    def comps(self, w):
        """Drop E/N (zero them) with probability comp_drop, else rotate E/N by a random angle about Z. In place."""
        n = w.shape[0]
        drop = torch.tensor(self.rng.random(n) < self.comp_drop, device=self.dev)
        th = torch.tensor(self.rng.uniform(0, 2 * np.pi, n), dtype=torch.float32, device=self.dev).view(-1, 1)
        e, nn = w[:, 0].clone(), w[:, 1].clone()
        w[:, 0] = torch.cos(th) * e - torch.sin(th) * nn
        w[:, 1] = torch.sin(th) * e + torch.cos(th) * nn
        w[drop, :2] = 0

    def augment(self, w, rows, starts, y, ne, bury):
        """Burial (share bury of the ne event windows) and component augmentation on copies; returns (w, y)."""
        w, y = w.clone(), list(y)
        j = np.where(self.rng.random(ne) < bury)[0]
        if len(j):
            r = np.array(rows[:ne])[j]
            own = 10 * np.log10(self.peak[r] / (self.noise[r] + 1e-30))
            if self.snr_match:
                snr = np.minimum(self.rng.uniform(BURY_LO, SNR_HI, len(j)), np.maximum(own, BURY_LO))
            else:
                snr = self.rng.uniform(BURY_LO, np.maximum(own, BURY_LO))
            yj = [y[t] for t in j]; wj = w[j]
            self.bury(wj, r, np.array(starts[:ne])[j], yj, snr)
            w[j] = wj
            for t, v in zip(j, yj):
                y[t] = v
        if self.comp_drop > 0:
            self.comps(w)
        return w, torch.tensor(y, device=self.dev)

    def batch(self, n, bury=0.0, views=1):
        k = n // 4
        starts, rows, y, nstarts, nrows = [], [], [], [], []
        for c in ["eq", "px", "su"]:
            got = 0
            while got < k:
                i = self.idx[c][min(np.searchsorted(self.w[c], self.rng.random()), len(self.idx[c]) - 1)]
                r = self.event_window(i, self.rng.uniform(O_LO, O_HI))
                if r is None:
                    continue
                starts.append(r[0]); rows.append(i); y.append(CLS.index(c) if r[1] else CLS.index("no")); got += 1
        got = 0
        while got < k:                                           # noise: half PNWML noise, half pre-onset stretches
            if self.rng.random() < 0.5:
                nrows.append(self.noise_rows(1)[0]); nstarts.append(self.rng.integers(0, self.N.shape[-1] - WIN + 1))
            else:
                i = self.rng.choice(self.ev_all)
                s = self.rng.integers(self.lo[i], ONSET - WIN - 5 * FS + 1) if ONSET - WIN - 5 * FS >= self.lo[i] else None
                if s is None:
                    continue
                starts.append(s); rows.append(i); y.append(CLS.index("no"))
            got += 1
        y += [CLS.index("no")] * len(nrows)
        w = [self.X[r, :, s:s + WIN] for r, s in zip(rows, starts)] + [self.N[r, :, s:s + WIN] for r, s in zip(nrows, nstarts)]
        w = torch.stack(w).float()
        ne = 3 * k                                                # event-trace windows come first
        if self.site_db > 0:
            j = np.where(self.rng.random(ne) < 0.5)[0]
            if len(j):
                w[j] = self.site(w[j])
        w1, y1 = self.augment(w, rows, starts, y, ne, bury)
        if views == 1:
            return w1, y1
        w2, y2 = self.augment(w[:ne], rows, starts, y[:ne], ne, 1.0)   # second view: event windows, always buried
        return w1, y1, w2, y2


def fixed_set(sampler, positions, seed):
    """Deterministic windows for validation: every trace at every position."""
    rows, starts, y, pos = [], [], [], []
    for c in ["eq", "px", "su"]:
        for i in sampler.idx[c]:
            for o in positions:
                r = sampler.event_window(i, o)
                if r is not None:
                    rows.append(i); starts.append(r[0]); pos.append(o)
                    y.append(CLS.index(c) if r[1] else CLS.index("no"))
    rng = np.random.default_rng(seed)
    pool = np.concatenate([sampler.nidx, sampler.ridx]) if sampler.rshare else sampler.nidx   # + Rainier noise when used
    nr = rng.choice(pool, min(len(pool), len(rows) // 3), replace=False)
    return rows, starts, np.array(y), np.array(pos), nr


@torch.no_grad()
def predict(model, prep, sampler, rows, starts, nr=(), bs=512):
    model.eval()
    out = []
    for j in range(0, len(rows), bs):
        w = torch.stack([sampler.X[r, :, s:s + WIN] for r, s in zip(rows[j:j + bs], starts[j:j + bs])]).float()
        out.append(torch.softmax(model(prep(w)), -1).cpu().numpy())
    for j in range(0, len(nr), bs):
        w = sampler.N[nr[j:j + bs], :, :WIN].float()
        out.append(torch.softmax(model(prep(w)), -1).cpu().numpy())
    return np.concatenate(out)


def buried_set(sampler, rows, starts, y, snr_db=None, seed=0, bs=512):
    """Fixed windows (from fixed_set) buried in noise at snr_db (default U(BURY_LO, own SNR)). Returns float16 windows and labels."""
    sampler.rng = np.random.default_rng(seed)
    rows, starts, y = np.asarray(rows), np.asarray(starts), list(y)
    own = 10 * np.log10(sampler.peak[rows] / (sampler.noise[rows] + 1e-30))
    if snr_db is None:
        snr_db = sampler.rng.uniform(BURY_LO, np.maximum(own, BURY_LO))
    snr_db = np.broadcast_to(snr_db, len(rows)).astype(float)
    out = []
    for j in range(0, len(rows), bs):
        w = torch.stack([sampler.X[r, :, s:s + WIN] for r, s in zip(rows[j:j + bs], starts[j:j + bs])]).float()
        yj = y[j:j + bs]
        sampler.bury(w, rows[j:j + bs], starts[j:j + bs], yj, snr_db[j:j + bs])
        y[j:j + bs] = yj; out.append(w.half())
    return torch.cat(out), np.array(y), own


@torch.no_grad()
def predict_w(model, prep, W, bs=512):
    model.eval()
    return np.concatenate([torch.softmax(model(prep(W[j:j + bs].float())), -1).cpu().numpy() for j in range(0, len(W), bs)])


def f1s(y, p):
    from sklearn.metrics import f1_score
    pred = p.argmax(1)
    macro = f1_score(y, pred, average="macro")
    m = np.isin(y, [1, 3])
    pxsu = f1_score(y[m], pred[m], labels=[1, 3], average="macro")
    return float(macro), float(pxsu)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--bs", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bury", type=float, default=0.5, help="share of event windows buried in noise (0 = v4)")
    ap.add_argument("--val", default="events", choices=["events", "stations"], help="hold out events (v6) or stations (v7)")
    ap.add_argument("--sta_alpha", type=float, default=0.0, help="draw weight n_station^-a within each class (0 = v6)")
    ap.add_argument("--rnoise_share", type=float, default=0.0, help="share of noise drawn from Rainier noise (0 = v6)")
    ap.add_argument("--site_db", type=float, default=0.0, help="max random site gain in dB on half the event windows (0 = off)")
    ap.add_argument("--snr_match", action="store_true", help="class-matched burial SNR U(BURY_LO, SNR_HI) (v12)")
    ap.add_argument("--comp_drop", type=float, default=0.0, help="share of windows that lose E/N; others get E/N rotated (v12)")
    ap.add_argument("--cons", type=float, default=0.0, help="weight of the clean/buried consistency KL (v12)")
    ap.add_argument("--logspec", action="store_true", help="dB spectrogram input, LOG_DR dB range (v14), instead of linear min-max")
    ap.add_argument("--device", default="cuda", help="cuda (default); cpu works but is very slow")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.manual_seed(a.seed)
    dev = a.device

    ev, X, env, nz, N = load(a.data, a.val)
    print(pd.crosstab(ev.cls, ev.split).to_string(), "\nnoise", nz.split.value_counts().to_dict(), flush=True)
    print("stations per split/class:\n", ev.groupby(["split", "cls"]).sta.nunique().unstack().to_string(), flush=True)
    model = load_quakexnet(device=dev, eval_mode=False)
    for mod in model.modules():                                   # from scratch: drop the v3 weights
        if hasattr(mod, "reset_parameters"):
            mod.reset_parameters()
    prep = Prep(model, dev, a.logspec)
    tr = Sampler(ev, X, env, nz, N, "train", dev, a.seed, a.sta_alpha, a.rnoise_share, a.site_db,
                 a.snr_match, a.comp_drop)
    print("noise pools train: pnwml", len(tr.nidx), "rainier", len(tr.ridx), flush=True)
    va = Sampler(ev, X, env, nz, N, "val", dev, a.seed + 1, rnoise_share=a.rnoise_share)   # buried val uses the same noise mix
    vrows, vstarts, vy, vpos, vnr = fixed_set(va, [-20, -10, 0, 10, 25, 40, 60, 80], a.seed)
    vy_all = np.concatenate([vy, np.full(len(vnr), CLS.index("no"))])
    vbw, vby, _ = buried_set(va, vrows, vstarts, vy, seed=a.seed) if a.bury > 0 else (None, None, None)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=4)
    best, bad, log = -1, 0, []
    for ep in range(a.epochs):
        model.train(); t0 = time.time(); tl = 0
        for _ in range(a.steps):
            if a.cons > 0:
                w, y, w2, y2 = tr.batch(a.bs, a.bury, views=2)
                ne = len(y2)
                lg = model(prep(torch.cat([w, w2])))
                l1, l2 = lg[:len(y)], lg[len(y):]
                loss = F.cross_entropy(lg, torch.cat([y, y2]))
                m = y[:ne] == y2
                if m.any():
                    pt = torch.softmax(l1[:ne][m].detach(), -1)
                    loss = loss + a.cons * F.kl_div(torch.log_softmax(l2[m], -1), pt, reduction="batchmean")
            else:
                w, y = tr.batch(a.bs, a.bury)
                loss = F.cross_entropy(model(prep(w)), y)
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item()
        p = predict(model, prep, va, vrows, vstarts, vnr)
        macro, pxsu = f1s(vy_all, p)
        bmacro, bpxsu = f1s(vby, predict_w(model, prep, vbw)) if vbw is not None else (macro, pxsu)
        score = (macro + bmacro) / 2                              # select on clean and buried validation alike
        sched.step(score)
        log.append(dict(epoch=ep, loss=tl / a.steps, val_macro_f1=macro, val_pxsu_f1=pxsu, val_buried_macro_f1=bmacro,
                        val_buried_pxsu_f1=bpxsu, score=score, lr=opt.param_groups[0]["lr"], s=round(time.time() - t0)))
        print(log[-1], flush=True)
        pd.DataFrame(log).to_csv(os.path.join(a.out, "log.csv"), index=False)
        if score > best:
            best, bad = score, 0
            torch.save(model.state_dict(), os.path.join(a.out, "best.pt"))
        else:
            bad += 1
            if bad >= a.patience:
                break
    json.dump(dict(vars(a), best_val_score=best, o_lo=O_LO, o_hi=O_HI, coda_db=CODA_DB, bury_lo=BURY_LO, snr_hi=SNR_HI),
              open(os.path.join(a.out, "config.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
