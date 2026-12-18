# envelope_pass.py
#
# Saves the continuous 1 s mean-square envelope (Z, 1-20 Hz) of every station-day that
# daily_detection_gpu.py processed, so the association can test whether a group of detections
# carries its own energy (the merge + energy rule in data/label_rules/merge_energy.py).
# The envelope is the same one daily_detection_gpu.envelope_ms uses for the detection snr column:
# same fetch, same clean_stream (location choice, 100 sps, gap merge with zeros), same filter.
# Only the Z channel is fetched (falls back to all channels when there is no Z, as envelope_ms does).
#
# Output: <out>/<year>/<NET>.<STA>_<YYYYMMDD>.npz with
#   e0  = envelope start (POSIX seconds, float64)
#   lms = log10 of the mean square per 1 s bin (float16; -inf where the trace is zero / a gap)
# <out>/env_log.csv is appended per station-day; a re-run with the same --out skips what it lists.
#
# Usage (surface env):
#   python envelope_pass.py --det ../data/detection_gpu --out ../data/envelopes --workers 10

import os
import sys
import time
import argparse
import warnings
import multiprocessing as mp

import numpy as np
import pandas as pd
import obspy
from obspy import UTCDateTime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings("ignore")

_ARGS = None
_PNW = None
_FDSN = None


def _init(args):
    global _ARGS, _PNW, _FDSN
    _ARGS = args
    from obspy.clients.fdsn import Client
    _FDSN = Client("IRIS")
    try:
        from pnwstore import WaveformClient
        _PNW = WaveformClient()
    except ImportError:
        _PNW = None


def _fetch(t0, t1, net, sta, cha):
    st = obspy.Stream()
    if _PNW is not None and t0.year <= _ARGS.pnwstore_end_year:
        try:
            st = _PNW.get_waveforms(network=net, station=sta, channel=cha, location="*", starttime=t0, endtime=t1)
        except Exception:
            st = obspy.Stream()
    if not len(st) and _ARGS.iris_cache:                  # full station-days saved by relabel_stream.iris_day
        f = os.path.join(_ARGS.iris_cache, f"{net}.{sta}", f"{t0.date}.mseed")
        if os.path.exists(f) and os.path.getsize(f):
            st = obspy.read(f).select(channel=cha.replace("?", "*") if "?" in cha else cha)
            st.trim(t0, t1)
    if not len(st):
        st = _FDSN.get_waveforms(net, sta, "*", cha, t0, t1)
    return st


def _work(task):
    # imported here so the workers do not need torch/cuda at import time of the parent
    from daily_detection_gpu import clean_stream, envelope_ms
    tag, net, sta, chn = task
    ts = time.time()
    t0 = UTCDateTime(tag[:8]); t1 = t0 + 86400 - 1
    try:
        try:
            st = _fetch(t0, t1, net, sta, chn + "Z")
        except Exception:
            st = obspy.Stream()
        if not len(st):
            st = _fetch(t0, t1, net, sta, chn + "*")
        st = clean_stream(st)
        env = envelope_ms(st) if len(st) else None
        if env is None:
            return dict(tag=tag, net=net, sta=sta, status="no_env", io_s=round(time.time() - ts, 2), err=None)
        e0, ms = env
        ydir = os.path.join(_ARGS.out, tag[:4]); os.makedirs(ydir, exist_ok=True)
        with np.errstate(divide="ignore"):
            lms = np.log10(ms.astype(np.float64)).astype(np.float16)
        np.savez_compressed(os.path.join(ydir, f"{net}.{sta}_{tag[:8]}.npz"), e0=np.float64(e0.timestamp), lms=lms)
        return dict(tag=tag, net=net, sta=sta, status="ok", io_s=round(time.time() - ts, 2), err=None)
    except Exception as e:
        return dict(tag=tag, net=net, sta=sta, status="error", io_s=round(time.time() - ts, 2), err=repr(e)[:200])


def main():
    import json
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", default="../data/detection_gpu", help="daily_detection_gpu.py output (its run_log.csv)")
    ap.add_argument("--out", default="../data/envelopes")
    ap.add_argument("--station_lists", default="../logs/mt_rainier_detections")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--pnwstore_end_year", type=int, default=2022)
    ap.add_argument("--start", default=None, help="YYYYMMDD, optional")
    ap.add_argument("--end", default=None, help="YYYYMMDD, optional")
    ap.add_argument("--iris_cache", default=None, help="folder of full IRIS station-days (NET.STA/YYYY-MM-DD.mseed), read before FDSN")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    L = pd.read_csv(os.path.join(args.det, "run_log.csv"), dtype=str)
    L = L[L.status == "ok"].drop_duplicates(["tag", "net", "sta"])
    if args.start:
        L = L[L.tag.str[:8] >= args.start]
    if args.end:
        L = L[L.tag.str[:8] <= args.end]
    log_path = os.path.join(args.out, "env_log.csv")
    if os.path.exists(log_path):
        done = pd.read_csv(log_path, dtype=str)
        done = set(zip(done.tag, done.net, done.sta))
        L = L[[k not in done for k in zip(L.tag, L.net, L.sta)]]
    # channel prefix from the saved per-day station list, as in daily_detection_gpu.py
    chn, tasks = {}, []
    for tag, net, sta in zip(L.tag, L.net, L.sta):
        if tag not in chn:
            js = os.path.join(args.station_lists, tag, f"stations_{tag[:13]}.json")
            chn[tag] = {(s["net"], s["sta"]): s["chn"] for s in json.load(open(js))}
        tasks.append((tag, net, sta, chn[tag][(net, sta)]))
    print(f"{len(tasks)} station-days to do", flush=True)
    if not tasks:
        return

    T0 = time.time()
    with mp.get_context("spawn").Pool(args.workers, initializer=_init, initargs=(args,)) as pool:
        for i, r in enumerate(pool.imap_unordered(_work, tasks, chunksize=4), 1):
            pd.DataFrame([r]).to_csv(log_path, mode="a", header=not os.path.exists(log_path), index=False)
            if i % 200 == 0 or i == len(tasks):
                el = time.time() - T0
                print(f"[{i}/{len(tasks)}] {el:.0f}s elapsed, {el/i:.2f} s/station-day, "
                      f"eta {(len(tasks)-i)*el/i/3600:.1f} h", flush=True)
    print(f"done: {len(tasks)} station-days in {time.time()-T0:.1f} s", flush=True)


if __name__ == "__main__":
    main()
