"""Real Mt. Rainier noise for training (step 3, v8 onward).

PNWML noise is regional; the summit stations sit in wind, ice and snow, and the low-SNR su that v4-v6 call px are
buried in that noise, not in PNWML's. This cuts 150 s windows from continuous Rainier station-days (the detector's
station lists, RAINIER stations only) that are free of any v3 detection (data/detection_gpu) by at least PAD s.

Preprocessing matches build_dataset --velocity and the detector: clean_stream, to_velocity, 25 Hz lowpass and
100 -> 50 Hz decimation, ENZ with missing components left zero (as seisbench stream_to_array does), each window
scaled by its max |x|.

Out (in --out):  rainier_noise.h5  X (M, 3, 7500) float16;  rainier_noise.csv  station_network_code, station_code,
station_channel_code, trace_start_time (same columns train.load uses for PNWML noise, so the year split applies).

Run with the surface env:  python src/retrain/rainier_noise.py --out /data/wsd01/ak287/quakexnet_retrain_vel
"""
import os, sys, glob, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd, h5py
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from daily_detection_gpu import clean_stream
from response import to_velocity
from build_dataset import decimate, COMP, FS
from train import RAINIER

ROOT = os.path.join(HERE, "..", "..")
LISTS = os.path.join(ROOT, "logs", "mt_rainier_detections")
DETS = os.path.join(ROOT, "data", "detection_gpu")
NW, PAD = 150 * FS, 60                                  # window samples at 50 Hz; seconds kept clear of detections
_PNW = None


def _init():
    global _PNW
    from pnwstore import WaveformClient
    _PNW = WaveformClient()


def station_days(y0, y1):
    out = []
    for d in sorted(glob.glob(os.path.join(LISTS, "*"))):
        tag = os.path.basename(d)
        if tag[:8] != tag[14:22] or not (y0 <= int(tag[:4]) <= y1):     # skip multi-day folders
            continue
        for js in glob.glob(os.path.join(d, "stations_*.json")):
            for s in json.load(open(js)):
                if s["sta"] in RAINIER and s["net"] != "SY":
                    out.append((tag, s["net"], s["sta"], s["chn"]))
    return out


def work(item):
    j, (tag, net, sta, chn), k, seed = item
    rng = np.random.default_rng(seed)
    det = os.path.join(DETS, tag[:4], f"{net}.{sta}_{tag}_events.csv")
    if not os.path.exists(det):                         # no v3 run for this station-day: cannot vouch it is quiet
        return j, None
    t0 = UTCDateTime(tag[:8])
    try:
        st = clean_stream(_PNW.get_waveforms(network=net, station=sta, channel=chn + "*", location="*",
                                             starttime=t0, endtime=t0 + 86400 - 1e-3))
        to_velocity(st)
    except Exception:
        return j, None
    x = np.zeros((3, 86400 * FS), np.float32)
    for tr in st:
        c = COMP.get(tr.stats.channel[-1])
        if c is None:
            continue
        tr = decimate(tr.copy())
        i0 = int(round((tr.stats.starttime - t0) * FS))
        d = tr.data[max(0, -i0):][:x.shape[1] - max(i0, 0)]
        x[c, max(i0, 0):max(i0, 0) + len(d)] = d
    busy = np.zeros(86400, bool)                        # per second
    for a, b in pd.read_csv(det, usecols=["start_time", "end_time"]).itertuples(index=False):
        busy[max(0, int(UTCDateTime(a) - t0) - PAD):max(0, int(UTCDateTime(b) - t0) + PAD)] = True
    okz = x[2].reshape(86400, FS).any(1)                # seconds with Z data
    good = ~busy & okz
    cs = np.concatenate([[0], np.cumsum(good)])
    starts = np.where(cs[150:] - cs[:-150] == 150)[0]   # 150 clean seconds in a row
    if not len(starts):
        return j, None
    out, t_out = [], []
    for s in rng.permutation(starts):
        if any(abs(s - u) < 150 for u in t_out):
            continue
        w = x[:, s * FS:s * FS + NW].astype(np.float64)
        w -= w.mean(-1, keepdims=True)
        m = np.abs(w).max()
        if m == 0:
            continue
        out.append((w / m).astype(np.float16)); t_out.append(s)
        if len(out) == k:
            break
    meta = [dict(station_network_code=net, station_code=sta, station_channel_code=chn,
                 trace_start_time=str(t0 + s)) for s in t_out]
    return j, (np.stack(out), meta)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_days", type=int, default=900, help="station-days sampled, 2010-2022")
    ap.add_argument("--per_day", type=int, default=8)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    sd = station_days(2010, 2022)
    rng = np.random.default_rng(a.seed)
    pick = [sd[i] for i in rng.choice(len(sd), min(a.n_days, len(sd)), replace=False)]
    print(len(sd), "Rainier station-days available,", len(pick), "sampled", flush=True)
    X, meta = [], []
    with Pool(a.procs, initializer=_init) as p:
        for n, (j, r) in enumerate(p.imap_unordered(work, [(j, s, a.per_day, a.seed + j) for j, s in enumerate(pick)])):
            if r is not None:
                X.append(r[0]); meta += r[1]
            if n % 100 == 0:
                print(n, len(meta), flush=True)
    m = pd.DataFrame(meta)
    with h5py.File(os.path.join(a.out, "rainier_noise.h5"), "w") as f:
        f["X"] = np.concatenate(X)
    m.to_csv(os.path.join(a.out, "rainier_noise.csv"), index=False)
    print("rainier noise", len(m), m.station_code.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
