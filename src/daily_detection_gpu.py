# daily_detection_gpu.py
#
# GPU re-implementation of daily_detection_dynamic.py. It is meant to give the same
# detections and also saves the time of each detection's peak (peak_index / peak_time),
# which the old logs lack.
#
# What changed vs daily_detection_dynamic.py:
#   - One long-running process for a whole date range instead of one subprocess per day.
#     The model is loaded once and the station list is read from the saved per-day
#     stations_*.json (or FDSN, once per day, if none is saved).
#   - The model runs on the GPU (before, it ran on the CPU: load_quakexnet() was never moved to cuda).
#   - seisbench's stream pre-processing (obspy zero-phase 25 Hz lowpass + decimate to 50 Hz)
#     runs on the GPU as an exact FFT convolution with the filter's impulse response.
#   - The per-window 1-20 Hz scipy filtfilt (a Python loop over every window and channel)
#     runs batched on the GPU. filtfilt is linear, so it is computed exactly as FFT
#     convolutions plus the zero-input response of the steady-state initial conditions.
#   - Whole station-days are windowed with unfold and run in large batches.
#   - Waveform reading (pnwstore / FDSN) runs in a few I/O threads while the GPU works.
# Two fixes of the original's behaviour:
#   - Output files are named NET.STA_..., not STA_... . The original skipped a station when a file with its
#     name existed, so on days when SY.LON (synthetic) had data, the real UW.LON was never processed.
#   - The SY network (IRIS synthetic seismograms) is skipped by default.
#
# Also stored per detection: snr = max 5 s RMS in [peak-30, peak+30] s over median 5 s RMS in
# [start-200, start-20] s, on the 1-20 Hz Z trace (the data/label_rules Phase 3 recipe).
# Output goes to <out>/<year>/; run_log.csv in <out> is appended per station-day, and a re-run
# with the same --out skips what it lists (resume).
#
# Usage:
#   python daily_detection_gpu.py --start 2019-07-01 --end 2019-07-31 --out ../data/detection_gpu
#   python daily_detection_gpu.py --start 2020-07-28 --end 2020-07-28 --out ../data/det --station_file stations_rainier16.json
#       add --weights models/quakexnet/base.pt.v13 --velocity to run the v13 model (it was trained on velocity)
#   add --save_probs to also keep the 10 s probability curves (float16 .npz per station-day)

import os
import sys
import json
import time
import queue
import argparse
import threading
import warnings

import numpy as np
import pandas as pd
import scipy.fft
import scipy.signal as ss
import torch
import torch.nn.functional as F
import obspy
from obspy import UTCDateTime

from load_model import load_quakexnet
from detect import smooth_moving_avg
from response import to_velocity

warnings.filterwarnings("ignore")

CLASSES = ["eq", "px", "no", "su"]          # model output order
DET_CLASSES = ["eq", "px", "su"]
IN_SAMPLES, STRIDE, FS = 5000, 500, 50
SECONDS_PER_STEP = STRIDE / FS               # 10 s
LOC_PREF = ["", "00", "01", "--"]


# ── exact GPU versions of the CPU filters ──────────────────────────────────────
class ZeroPhaseLowpass:
    """obspy Trace.filter('lowpass', freq=25, corners=4, zerophase=True) at 100 Hz:
    sosfilt forward, then sosfilt on the reversed result, zero initial state.
    Each pass is a causal convolution with the impulse response, done by FFT in float64."""

    def __init__(self, freq=25.0, df=100.0, corners=4, device="cuda"):
        z, p, k = ss.iirfilter(corners, freq / (0.5 * df), btype="lowpass", ftype="butter", output="zpk")
        sos = ss.zpk2sos(z, p, k)
        imp = np.zeros(4096); imp[0] = 1.0
        h = ss.sosfilt(sos, imp)
        L = int(np.nonzero(np.abs(h) > 1e-17 * np.abs(h).max())[0][-1]) + 1
        self.h = torch.tensor(h[:L], dtype=torch.float64, device=device)
        self.cache = {}

    def _conv(self, x):
        n = x.shape[-1]
        nfft = 1 << int(np.ceil(np.log2(n + self.h.shape[0])))
        if nfft not in self.cache:
            self.cache = {nfft: torch.fft.rfft(self.h, nfft)}
        return torch.fft.irfft(torch.fft.rfft(x, nfft) * self.cache[nfft], nfft)[..., :n]

    def __call__(self, x):
        y = self._conv(x)
        return self._conv(y.flip(-1)).flip(-1)


class BatchFiltFilt:
    """scipy.signal.filtfilt(b, a, x) with the defaults used in WaveformPreprocessor
    (padtype='odd', padlen=3*max(len(a), len(b)), lfilter_zi initial conditions), for a batch of equal-length rows."""

    def __init__(self, b, a, n, device="cuda", dtype=torch.float64):
        self.edge = 3 * max(len(a), len(b))
        m = n + 2 * self.edge
        imp = np.zeros(m); imp[0] = 1.0
        h = ss.lfilter(b, a, imp)                                  # impulse response, length m
        r = ss.lfilter(b, a, np.zeros(m), zi=ss.lfilter_zi(b, a))[0]  # zero-input response for state zi
        self.m = m
        self.nfft = int(scipy.fft.next_fast_len(2 * m - 1))
        self.dtype = dtype
        self.H = torch.fft.rfft(torch.tensor(h, dtype=dtype, device=device), self.nfft)
        self.r = torch.tensor(r, dtype=dtype, device=device)

    def _lfilter(self, x):
        y = torch.fft.irfft(torch.fft.rfft(x, self.nfft) * self.H, self.nfft)[..., : self.m]
        return y + x[..., :1] * self.r

    def __call__(self, x):
        e = self.edge
        left = 2 * x[..., :1] - x[..., 1:e + 1].flip(-1)
        right = 2 * x[..., -1:] - x[..., -(e + 1):-1].flip(-1)
        ext = torch.cat([left, x, right], dim=-1)
        y = self._lfilter(ext)
        y = self._lfilter(y.flip(-1)).flip(-1)
        return y[..., e:-e]


class GPUDetector:
    def __init__(self, device="cuda", batch=2048, fp64_filter=True, weights=None):
        self.dev = device
        self.batch = batch
        self.model = load_quakexnet(device=device) if weights is None else load_quakexnet(weights, device=device)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.lowpass = ZeroPhaseLowpass(device=device)
        b, a = ss.butter(4, [1 / 25, 20 / 25], btype="band")
        self.bandpass = BatchFiltFilt(b, a, IN_SAMPLES, device=device,
                                      dtype=torch.float64 if fp64_filter else torch.float32)
        self.taper = torch.tensor(ss.windows.tukey(IN_SAMPLES, alpha=0.1), dtype=torch.float32, device=device)
        t = torch.arange(IN_SAMPLES, dtype=torch.float32, device=device)
        self.t, self.tm = t, t.mean()
        self.tvar = ((t - self.tm) ** 2).sum()

    # seisbench annotate_stream_pre: lowpass + decimate 100 -> 50 Hz
    def resample_stream(self, st):
        for tr in st:
            if tr.stats.sampling_rate == FS:
                continue
            if tr.stats.sampling_rate == 2 * FS:
                x = torch.tensor(np.asarray(tr.data, dtype=np.float64), device=self.dev)
                tr.data = self.lowpass(x)[::2].cpu().numpy()
                tr.stats.sampling_rate = FS
            else:                                                 # same fallback as seisbench
                tr.resample(FS, no_filter=True)

    def preprocess(self, w):
        """WaveformPreprocessor + spectrogram + min-max, on a (B, 3, 5000) float32 batch."""
        slope = (w * (self.t - self.tm)).sum(-1, keepdim=True) / self.tvar
        icpt = w.mean(-1, keepdim=True) - slope * self.tm
        w = (w - (slope * self.t + icpt)) * self.taper
        w = self.bandpass(w.to(self.bandpass.dtype)).float()
        std = torch.std(torch.abs(w.reshape(w.shape[0], -1)), dim=1).view(-1, 1, 1)
        w = w / (std + 1e-10)
        spec = self.model.compute_spectrogram(w, fs=FS, nperseg=256, overlap=0.5)[0]
        return self.model.normalize_spectrogram_minmax(spec)

    @torch.no_grad()
    def predict_block(self, block):
        """block: (3, N) float64 array at 50 Hz -> (n_windows, 4) softmax probabilities."""
        x = torch.tensor(block, dtype=torch.float32, device=self.dev)
        wins = x.unfold(-1, IN_SAMPLES, STRIDE).permute(1, 0, 2)  # (W, 3, 5000)
        out = []
        for i in range(0, wins.shape[0], self.batch):
            out.append(torch.softmax(self.model(self.preprocess(wins[i:i + self.batch].contiguous())), -1))
        return torch.cat(out).cpu().numpy()

    def annotate(self, st):
        """Same output as model.annotate(st, stride=500): list of (start UTCDateTime, probs (n, 4))."""
        st = st.copy()
        st.merge(-1)
        if not len(st):
            return []
        self.resample_stream(st)
        m = self.model
        argdict = {"stride": STRIDE, "sampling_rate": FS}
        comp_dict, _ = m._build_comp_dict(st, True)
        groups = m._grouping.group_stream(st, strict=False, min_length_s=(IN_SAMPLES - 1) / FS, comp_dict=comp_dict)
        res = []
        for g in groups:
            t0, block, _ = m.stream_to_array(g, argdict)
            if block.shape[-1] < IN_SAMPLES:
                continue
            res.append((t0 + (IN_SAMPLES // 2) / FS, self.predict_block(block)))
        return res


# ── detection with peak time (same thresholds as detect.detect_event_windows) ──
def detect_with_peak(s, enter_thr=0.15, exit_thr=0.15, peak_thr=0.5):
    out = []; inside = False
    for i, v in enumerate(s):
        if not inside and v >= enter_thr:
            st, mx, mi, vals, inside = i, v, i, [v], True
        elif inside:
            vals.append(v)
            if v > mx:
                mx, mi = v, i
            if v < exit_thr:
                if mx >= peak_thr:
                    out.append((st, i, mi, mx, float(np.mean(vals)), float(np.trapz(vals))))
                inside = False
    if inside and mx >= peak_thr:
        out.append((st, len(s) - 1, mi, mx, float(np.mean(vals)), float(np.trapz(vals))))
    return out


def detections(parts, net, sta, env, t0, t1):
    """Detection records of one station from GPUDetector.annotate output: smooth each class's probability over
    5 steps (50 s), then detect_with_peak (enter 0.15, exit 0.15, keep if the peak reaches 0.5). Times are window
    centres; detections entirely outside [t0, t1] are dropped."""
    recs = []
    for pstart, P in parts:
        for ci, cls in enumerate(CLASSES):
            if cls not in DET_CLASSES:
                continue
            s = smooth_moving_avg(P[:, ci].astype(np.float64))
            for si, ei, pi, mx, mean, auc in detect_with_peak(s):
                a, b = pstart + si * SECONDS_PER_STEP, pstart + ei * SECONDS_PER_STEP
                if b < t0 or a > t1:
                    continue
                recs.append(dict(station=sta, network=net, **{"class": cls}, auc=auc, mean_prob=mean,
                                 max_prob=mx, start_index=si, end_index=ei, peak_index=pi,
                                 start_time=str(a), end_time=str(b),
                                 peak_time=str(pstart + pi * SECONDS_PER_STEP),
                                 snr=detection_snr(env, a, pstart + pi * SECONDS_PER_STEP)))
    return recs


def clean_stream(st):
    """Location de-duplication, resample to 100 sps and gap merge, as in daily_detection_dynamic.py."""
    seen = {}
    for tr in st:
        c, l = tr.stats.channel, tr.stats.location
        if c not in seen:
            seen[c] = l
        else:
            cur = LOC_PREF.index(seen[c]) if seen[c] in LOC_PREF else 999
            new = LOC_PREF.index(l) if l in LOC_PREF else 999
            if new < cur:
                seen[c] = l
    st = obspy.Stream([tr for tr in st if tr.stats.location == seen.get(tr.stats.channel, tr.stats.location)])
    for tr in st:
        if tr.stats.sampling_rate != 100.0:
            tr.resample(100.0)
    st.sort()
    st.merge(method=1, fill_value=0, interpolation_samples=0)
    return st


# ── detection SNR (same recipe as data/label_rules/phase3: Z, 1-20 Hz, 1 s mean-square bins) ──
SNR_NOISE, SNR_SIGNAL = (-200, -20), (-30, 30)    # noise rel. to detection start, signal rel. to peak


def envelope_ms(st):
    """1 s mean-square envelope of the 1-20 Hz Z trace -> (start UTCDateTime, float32 array) or None."""
    z = [tr for tr in st if tr.stats.channel.endswith("Z")] or list(st)
    if not z:
        return None
    tr = z[0].copy()
    try:
        tr.detrend("demean"); tr.taper(0.02, max_length=14)
        tr.filter("bandpass", freqmin=1, freqmax=20, corners=4, zerophase=True)
    except Exception:
        return None
    fs = int(round(tr.stats.sampling_rate)); x = tr.data.astype(np.float64) ** 2
    n = len(x) // fs
    return tr.stats.starttime, x[:n * fs].reshape(n, fs).mean(1).astype(np.float32)


def detection_snr(env, ts, tp):
    """max 5 s RMS in [tp-30, tp+30] / median 5 s RMS in [ts-200, ts-20]; NaN if either window lacks data."""
    if env is None:
        return np.nan
    e0, ms = env

    def rms5(a, b):
        i, j = max(int(np.floor(a - e0)), 0), min(int(np.floor(b - e0)), len(ms))
        seg = ms[i:j]; m = len(seg) // 5
        return np.sqrt(seg[:m * 5].reshape(m, 5).mean(1)) if m else np.array([])
    nz, sg = rms5(ts + SNR_NOISE[0], ts + SNR_NOISE[1]), rms5(tp + SNR_SIGNAL[0], tp + SNR_SIGNAL[1])
    if not len(nz) or not len(sg) or np.median(nz) == 0:
        return np.nan
    return float(sg.max() / np.median(nz))


# ── driver ─────────────────────────────────────────────────────────────────────
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True)
    ap.add_argument("--end", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--station_lists", default="../logs/mt_rainier_detections",
                    help="folder with the saved per-day stations_*.json from the original run")
    ap.add_argument("--station_file", default=None,
                    help='one JSON list of {"net", "sta", "chn"} used for every day (e.g. stations.json); overrides --station_lists')
    ap.add_argument("--io_threads", type=int, default=4)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--min_duration_hours", type=float, default=1.0)
    ap.add_argument("--pnwstore_end_year", type=int, default=2022)
    ap.add_argument("--save_probs", action="store_true")
    ap.add_argument("--iris_cache", default=None, help="folder of full IRIS station-days (NET.STA/YYYY-MM-DD.mseed), read before FDSN")
    ap.add_argument("--stations", default=None, help="comma list to restrict stations (testing)")
    ap.add_argument("--skip_networks", default="SY",
                    help="SY = IRIS synthetic seismograms (0.5 Hz LX channels), not real data; pass '' to keep")
    ap.add_argument("--weights", default=None, help="model state_dict (default: v3 weights from load_model)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda (default when a GPU is visible) or cpu")
    ap.add_argument("--velocity", action="store_true",
                    help="remove the instrument response first (needed for models trained on velocity, v6 onward)")
    args = ap.parse_args()
    torch.set_num_threads(1)
    os.makedirs(args.out, exist_ok=True)

    from obspy.clients.fdsn import Client
    fdsn = Client("IRIS")
    try:
        from pnwstore import WaveformClient
    except ImportError:
        WaveformClient = None
    local = threading.local()          # pnwstore uses sqlite, which cannot be shared between threads

    def pnw():
        if WaveformClient is None:
            return None
        if not hasattr(local, "c"):
            local.c = WaveformClient()
        return local.c

    # task list: one per station-day
    # resume: station-days already in the run log are skipped
    log_path = os.path.join(args.out, "run_log.csv")
    done_keys = set()
    if os.path.exists(log_path):
        L = pd.read_csv(log_path, dtype=str)
        done_keys = set(zip(L.tag, L.net, L.sta))
    tasks, no_list = [], []
    d = UTCDateTime(args.start)
    while d <= UTCDateTime(args.end):
        t0, t1 = d, d + 86400 - 1
        tag = f"{t0.strftime('%Y%m%d_%H%M')}_{t1.strftime('%Y%m%d_%H%M')}"
        js = args.station_file or os.path.join(args.station_lists, tag, f"stations_{t0.strftime('%Y%m%d_%H%M')}.json")
        if not os.path.exists(js):
            no_list.append(tag); d += 86400
            continue
        for s in json.load(open(js)):
            if args.stations and s["sta"] not in args.stations.split(","):
                continue
            if s["net"] in args.skip_networks.split(","):
                continue
            if (tag, s["net"], s["sta"]) in done_keys:
                continue
            tasks.append((t0, t1, tag, s["net"], s["sta"], s["chn"]))
        d += 86400
    if no_list:
        with open(os.path.join(args.out, "days_without_station_list.txt"), "w") as f:
            f.write("\n".join(no_list) + "\n")
    print(f"{len(tasks)} station-days to do ({len(done_keys)} already done, "
          f"{len(no_list)} days skipped: no saved station list)", flush=True)
    if not tasks:
        return

    def fetch(t0, t1, net, sta, chn):
        st = obspy.Stream()
        if pnw() is not None and t0.year <= args.pnwstore_end_year:
            try:
                st = pnw().get_waveforms(network=net, station=sta, channel=chn + "*", location="*",
                                       starttime=t0, endtime=t1)
            except Exception:
                st = obspy.Stream()
        if not len(st) and args.iris_cache:              # full station-days saved by relabel_stream.iris_day
            f = os.path.join(args.iris_cache, f"{net}.{sta}", f"{t0.date}.mseed")
            if os.path.exists(f) and os.path.getsize(f) > 0:
                try:
                    st = obspy.read(f).select(channel=chn + "*").trim(t0, t1)
                except Exception:
                    st = obspy.Stream()
        if not len(st):
            # the band in the station file is the station's current one; older data may sit on another band
            # (UW.RER was EH in 2020, HH later), so try the others before giving up
            bands = [chn] + [b + chn[1:] for b in "HEB" if b + chn[1:] != chn]
            for k, c in enumerate(bands):
                try:
                    st = fdsn.get_waveforms(net, sta, "*", c + "*", t0, t1)
                    break
                except Exception:
                    if k == len(bands) - 1:
                        raise
        return st

    q_in, q_out = queue.Queue(), queue.Queue(maxsize=2 * args.io_threads)
    for t in tasks:
        q_in.put(t)

    def loader():
        while True:
            try:
                t = q_in.get_nowait()
            except queue.Empty:
                q_out.put(None); return
            t0, t1, tag, net, sta, chn = t
            ts = time.time()
            try:
                st = clean_stream(fetch(t0, t1, net, sta, chn))
                if args.velocity:
                    to_velocity(st)
                env = envelope_ms(st) if len(st) else None
                err = None
            except Exception as e:
                st, env, err = None, None, repr(e)
            q_out.put((t, st, env, err, time.time() - ts))

    det = GPUDetector(device=args.device, batch=args.batch, weights=args.weights)
    threads = [threading.Thread(target=loader, daemon=True) for _ in range(args.io_threads)]
    T0 = time.time()
    for th in threads:
        th.start()
    done = alive = 0; alive = len(threads); t_gpu = t_io = 0.0
    while alive:
        item = q_out.get()
        if item is None:
            alive -= 1; continue
        (t0, t1, tag, net, sta, chn), st, env, err, dt_io = item
        t_io += dt_io
        ts = time.time()
        status = "ok"
        recs = []
        ydir = os.path.join(args.out, tag[:4]); os.makedirs(ydir, exist_ok=True)
        if err:
            status = "fetch_error"
        elif not st or sum(tr.stats.npts for tr in st) < args.min_duration_hours * 3600 * 100:
            status = "insufficient"
        else:
            parts = det.annotate(st)
            probs_save = {}
            for k, (pstart, P) in enumerate(parts):
                if args.save_probs:
                    probs_save[f"p{k}"] = P.astype(np.float16); probs_save[f"t{k}"] = np.array(str(pstart))
            recs = detections(parts, net, sta, env, t0, t1)
            if args.save_probs and probs_save:
                np.savez_compressed(os.path.join(ydir, f"{net}.{sta}_{tag}_probs.npz"), **probs_save)
        if args.device == "cuda":
            torch.cuda.synchronize()
        t_gpu += time.time() - ts
        cols = ["station", "network", "class", "auc", "mean_prob", "max_prob", "start_index", "end_index",
                "peak_index", "start_time", "end_time", "peak_time", "snr"]
        if status == "ok":
            pd.DataFrame(recs, columns=cols).to_csv(os.path.join(ydir, f"{net}.{sta}_{tag}_events.csv"), index=False)
        done += 1
        pd.DataFrame([dict(tag=tag, net=net, sta=sta, status=status, n=len(recs), io_s=round(dt_io, 2),
                           gpu_s=round(time.time() - ts, 2), err=err)]).to_csv(
            log_path, mode="a", header=not os.path.exists(log_path), index=False)
        if done % 25 == 0 or done == len(tasks):
            el = time.time() - T0
            print(f"[{done}/{len(tasks)}] {el:.0f}s elapsed, {el/done:.2f} s/station-day "
                  f"(io {t_io/done:.2f}, gpu+detect {t_gpu/done:.2f})", flush=True)
    print(f"done: {len(tasks)} station-days in {time.time()-T0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
