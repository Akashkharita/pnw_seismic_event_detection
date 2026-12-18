"""How long would relabelling catalog_v2 (2010-2025) with the event-level model take? Times each stage on real data.

  pick: the pickers (a4 x3 seeds, PhaseNet stead + volpick) on event_net wave/*.npz traces, as pick_summit.pick does
        them now (one trace at a time) and batched over many traces on the GPU
        PYTHONPATH=/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/retrain/bench_relabel_cost.py pick
  read: one day of every station: pnwstore (2022) or IRIS FDSN (2024), clean, response -> velocity, decimate
        ~/miniconda3/envs/surface/bin/python src/retrain/bench_relabel_cost.py read
"""
import os, sys, time, glob
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
WAVE = "/data/wsd01/ak287/event_net/wave"
N_EV = 40


def bench_pick():
    import torch, obspy, seisbench.models as sbm
    from surfcat.pick.model import SuSpecPicker
    from surfcat.pick.evaluate import RUNS, clip_stitch, window_starts, STRIDE
    dev = "cuda"
    a4 = [SuSpecPicker.load(os.path.join(RUNS, f"a4_s{s}", "best")).to(dev).eval() for s in range(3)]
    pn = {k: sbm.PhaseNet.from_pretrained(k).to(dev).eval() for k in ["stead", "volpick"]}
    fs = sorted(glob.glob(os.path.join(WAVE, "*.npz")))[::50][:N_EV]
    X = [(x, ns, str(z["t0"])) for f in fs for z in [np.load(f)] for x, ns in zip(z["data"], z["stations"])]
    print(f"{len(fs)} events, {len(X)} event-stations ({len(X) / len(fs):.1f} per event)", flush=True)

    torch.cuda.synchronize(); t = time.time()                   # as now: one trace at a time
    for x, ns, t0 in X:
        with torch.no_grad():
            [clip_stitch(m, x.astype(np.float64), dev, classes=(0, 2), stride=1500) for m in a4]
            st = obspy.Stream([obspy.Trace(x[k].astype(np.float64), header=dict(network=ns.split(".")[0], station=ns.split(".")[1],
                               channel="HH" + c, sampling_rate=100, starttime=obspy.UTCDateTime(t0))) for k, c in enumerate("ZNE")])
            [m.annotate(st) for m in pn.values()]
    torch.cuda.synchronize(); seq = (time.time() - t) / len(X)
    print(f"as now: {seq * 1e3:.0f} ms per event-station", flush=True)

    # batched: every window of every trace in big batches (the stitching / max afterwards is cheap numpy)
    D = np.stack([x for x, _, _ in X]).astype(np.float32)              # (T, 3, 18000)
    def windows(win, stride):
        s = window_starts(D.shape[-1], win, stride, 0)
        w = np.stack([D[:, :, a:a + win] for a in s], 1).reshape(-1, 3, win)
        w = w - w.mean(-1, keepdims=True)
        return w
    out = {}
    with torch.no_grad():
        w = windows(12000, 1500); w = w / (w.std(-1, keepdims=True) + 1e-10)
        torch.cuda.synchronize(); t = time.time()
        for m in a4:
            for i in range(0, len(w), 256):
                torch.softmax(m(torch.from_numpy(w[i:i + 256]).to(dev), logits=True), 1)[:, [0, 2]].cpu()
        torch.cuda.synchronize(); out["a4 x3"] = (time.time() - t) / len(X)
        w = windows(3001, 1500); w = w / (np.abs(w).max(-1, keepdims=True) + 1e-10)
        torch.cuda.synchronize(); t = time.time()
        for m in pn.values():
            for i in range(0, len(w), 1024):
                m(torch.from_numpy(w[i:i + 1024]).to(dev)).cpu()
        torch.cuda.synchronize(); out["PhaseNet x2"] = (time.time() - t) / len(X)
    for k, v in out.items():
        print(f"batched {k}: {v * 1e3:.1f} ms per event-station", flush=True)
    print(f"batched total: {sum(out.values()) * 1e3:.1f} ms per event-station (as now {seq * 1e3:.0f})")


def bench_read():
    import obspy
    from obspy import UTCDateTime
    from obspy.clients.fdsn import Client
    from pnwstore import WaveformClient
    sys.path.insert(0, os.path.join(HERE, ".."))
    from daily_detection_gpu import clean_stream
    from response import to_velocity
    from build_dataset import decimate
    from pick_summit import STATIONS
    for day, src in [("2022-06-15", "pnwstore"), ("2024-06-15", "IRIS")]:
        cl = WaveformClient() if src == "pnwstore" else Client("IRIS")
        a = UTCDateTime(day); tr_, tp, n = 0.0, 0.0, 0
        for ns in STATIONS:
            net, sta = ns.split(".")
            t = time.time()
            try:
                st = cl.get_waveforms(network=net, station=sta, channel="?H?", location="*", starttime=a, endtime=a + 86400 - 0.01)
            except Exception:
                continue
            tr_ += time.time() - t; t = time.time()
            bands = [c for c in "HEB" if st.select(channel=c + "HZ")]
            if not bands:
                continue
            try:
                st = clean_stream(st.select(channel=bands[0] + "H?")); v = st.copy(); to_velocity(v)
                [decimate(x.copy()) for x in v]
            except Exception:
                continue
            tp += time.time() - t; n += 1
        print(f"{day} {src}: {n} stations, read {tr_:.0f} s, clean+velocity+decimate {tp:.0f} s "
              f"({(tr_ + tp) / max(n, 1):.1f} s per station-day, one thread)", flush=True)


if __name__ == "__main__":
    {"pick": bench_pick, "read": bench_read}[sys.argv[1]]()
