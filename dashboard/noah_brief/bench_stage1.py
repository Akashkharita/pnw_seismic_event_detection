"""Stage-1 compute benchmark for the implementation section: one station-day (UW.RCM, 2020-07-28, HH 100 Hz) through
GPUDetector.annotate on the GPU and on the CPU with 1 and 4 threads. Prints seconds per station-day."""
import os, sys, time, warnings
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "../../src")); warnings.filterwarnings("ignore")
import torch
from obspy import UTCDateTime
from daily_detection_gpu import GPUDetector, clean_stream
from pnwstore import WaveformClient

t0 = UTCDateTime("2020-07-28"); st = WaveformClient().get_waveforms(network="UW", station="RCM", channel="HH?", location="*", starttime=t0, endtime=t0 + 86399.99)
st = clean_stream(st); print(st.__str__().splitlines()[0], len(st), "traces")
for dev, th in [("cuda", None), ("cpu", 1), ("cpu", 4)]:
    if th: torch.set_num_threads(th)
    d = GPUDetector(device=dev, batch=256 if dev == "cpu" else 2048)
    d.annotate(st.slice(t0, t0 + 1800))                      # warm-up
    if dev == "cuda": torch.cuda.synchronize()
    a = time.time(); r = d.annotate(st)
    if dev == "cuda": torch.cuda.synchronize()
    print(f"{dev} threads={th}: {time.time() - a:.1f} s per station-day ({sum(len(p) for _, p in r)} windows)", flush=True)
