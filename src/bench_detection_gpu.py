# Check that daily_detection_gpu.py reproduces the original CPU annotate, and time both, on a few station-days.
#   python bench_detection_gpu.py --day 2019-07-01 --stations RCM,LON,PANH
import sys, json, time, argparse, numpy as np, torch, obspy
from obspy import UTCDateTime
sys.argv_backup = list(sys.argv)
from load_model import load_quakexnet
import daily_detection_gpu as G
ap = argparse.ArgumentParser(); ap.add_argument("--day", default="2019-07-01"); ap.add_argument("--stations", default=None)
ap.add_argument("--cpu_threads", type=int, default=0); ap.add_argument("--fp32", action="store_true"); args = ap.parse_args()
if args.cpu_threads: torch.set_num_threads(args.cpu_threads)
from pnwstore import WaveformClient
pnw = WaveformClient()
t0 = UTCDateTime(args.day); t1 = t0 + 86399
tag = f"{t0.strftime('%Y%m%d_%H%M')}_{t1.strftime('%Y%m%d_%H%M')}"
S = json.load(open(f"../logs/mt_rainier_detections/{tag}/stations_{t0.strftime('%Y%m%d_%H%M')}.json"))
if args.stations: S = [s for s in S if s["sta"] in args.stations.split(",")]
cpu = load_quakexnet()                    # original: model stays on the CPU
gpu = G.GPUDetector(fp64_filter=not args.fp32)
for s in S:
    ta = time.time(); st = pnw.get_waveforms(network=s["net"], station=s["sta"], channel=s["chn"] + "*", location="*", starttime=t0, endtime=t1)
    st = G.clean_stream(st); t_io = time.time() - ta
    if not len(st): print(s["sta"], "no data"); continue
    ta = time.time(); ref = cpu.annotate(st, stride=500); t_cpu = time.time() - ta
    torch.cuda.synchronize(); ta = time.time(); new = gpu.annotate(st); torch.cuda.synchronize(); t_gpu = time.time() - ta
    # compare
    diffs = []; n = 0
    for k, (pstart, P) in enumerate(new):
        for ci, c in enumerate(G.CLASSES):
            tr = [t for t in ref.select(channel=f"QuakeXNet_{c}") if abs(t.stats.starttime - pstart) < 1e-3]
            assert len(tr) == 1, (s["sta"], c, pstart, [t.stats.starttime for t in ref.select(channel=f"QuakeXNet_{c}")])
            assert len(tr[0].data) == len(P), (len(tr[0].data), len(P))
            diffs.append(np.abs(tr[0].data - P[:, ci]).max()); n = len(P)
    nref = len(ref.select(channel="QuakeXNet_eq"))
    print(f"{s['sta']:6s} comps={len(st)} windows={n:5d} parts new/ref={len(new)}/{nref} max|dP|={max(diffs):.2e} "
          f"io={t_io:.1f}s cpu_annotate={t_cpu:.1f}s gpu_annotate={t_gpu:.2f}s speedup={t_cpu/t_gpu:.0f}x", flush=True)
