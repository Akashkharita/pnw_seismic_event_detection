# Data for dashboard stage 4d (GPU re-run of detection) -> data/label_rules/gpu_rerun.json
#   curves : CPU (seisbench annotate) vs GPU probabilities, UW.RCM 2019-07-01, busiest 3 h
#   strips : old-log vs GPU detections on 2019-07-01 for OBSR (old log from before the 2026-04-08 fix) and RER (after)
#   match  : exact-match share of old detections, by old log file date (2019-07 test month)
#   years  : production log files per year by code version: before 2026-04-08 (older script), 2026-04-08 to
#            2026-04-23 04:35 UTC (kept only the first data segment per channel, fixed in bbd3530), after (current)
#   run    : progress snapshot of data/detection_gpu/run_log.csv
# Run from the repo root with the surface env (needs torch + pnwstore):
#   ~/miniconda3/envs/surface/bin/python data/label_rules/export_gpu_rerun.py
import os, sys, glob, json, time, re
import numpy as np, pandas as pd
sys.path.insert(0, os.path.abspath("src")); os.chdir("src")
import torch
from obspy import UTCDateTime
from pnwstore import WaveformClient
from load_model import load_quakexnet
import daily_detection_gpu as G

OLD = "../logs/mt_rainier_detections"; DAY = "20190701_0000_20190701_2359"; t0 = UTCDateTime("2019-07-01")
out = {}

# ---- curves
st = G.clean_stream(WaveformClient().get_waveforms(network="UW", station="RCM", channel="HH*", location="*",
                                                   starttime=t0, endtime=t0 + 86399))
ref = load_quakexnet().annotate(st, stride=500)
pstart, P = G.GPUDetector().annotate(st)[0]
cpu = {c: ref.select(channel=f"QuakeXNet_{c}")[0].data for c in G.CLASSES}
n = min(len(P), len(cpu["eq"]))
act = sum(cpu[c][:n] for c in G.DET_CLASSES)
w = 1080                                                   # 3 h of 10 s steps
k = int(np.argmax(np.convolve(act, np.ones(w), "valid")))
out["curves"] = dict(sta="UW.RCM", day="2019-07-01", t0_s=float(pstart - t0) + k * 10, dt=10,
                     cpu={c: np.round(cpu[c][k:k + w], 4).tolist() for c in G.DET_CLASSES},
                     gpu={c: np.round(P[k:k + w, G.CLASSES.index(c)], 4).tolist() for c in G.DET_CLASSES},
                     maxdiff=float(max(np.abs(cpu[c][:n] - P[:n, G.CLASSES.index(c)]).max() for c in G.CLASSES)))

# ---- strips
def secs(s): return (pd.to_datetime(s) - pd.Timestamp("2019-07-01", tz="UTC")).dt.total_seconds()
strips = []
for net, sta in (("CC", "OBSR"), ("UW", "RER")):
    g = glob.glob(f"{OLD}/{DAY}/{sta}_*_events.csv")[0]
    o = pd.read_csv(g); o = o[o.network == net]
    nw = pd.read_csv(f"../data/detection_gpu_test/2019-07/{net}.{sta}_{DAY}_events.csv")
    rows = lambda d: [[c, int(a), int(b), round(float(m), 3)] for c, a, b, m in
                      zip(d["class"], secs(d.start_time), secs(d.end_time), d.max_prob)]
    key = ["class", "start_time", "end_time"]
    exact = len(o.merge(nw, on=key)) if len(o) else 0
    strips.append(dict(sta=f"{net}.{sta}", old_date=time.strftime("%Y-%m-%d", time.gmtime(os.path.getmtime(g))),
                       old=rows(o), new=rows(nw), exact=exact))
out["strips"] = strips

# ---- match by old file date (same logic as the scratch comparison)
agg = {}
for f in glob.glob("../data/detection_gpu_test/2019-07/*_events.csv"):
    ns, rest = os.path.basename(f).split("_", 1); tag = rest.replace("_events.csv", ""); net, sta = ns.split(".")
    for g in glob.glob(f"{OLD}/{tag}/{sta}_*_events.csv"):
        nw, o = pd.read_csv(f), pd.read_csv(g); o = o[o.network == net]
        for d in (nw, o):
            for c in ("start_time", "end_time"): d[c] = pd.to_datetime(d[c]).dt.round("1s")
        dt = time.strftime("%Y-%m-%d", time.gmtime(os.path.getmtime(g)))
        a = agg.setdefault(dt, dict(files=0, n_old=0, n_new=0, n_match=0))
        a["files"] += 1; a["n_old"] += len(o); a["n_new"] += len(nw)
        a["n_match"] += len(nw.merge(o, on=["class", "start_time", "end_time"]))
out["match"] = agg

# ---- per-year file counts by code version
fix1, fix2 = UTCDateTime("2026-04-08").timestamp, UTCDateTime("2026-04-23T04:35").timestamp; yrs = {}
for f in glob.glob(f"{OLD}/2*/*_events.csv"):
    m = re.match(r"(\d{4})\d{4}_0000_(\d{8})_2359$", os.path.basename(os.path.dirname(f)))
    if not m or m.group(1) != m.group(2)[:4]:
        continue
    t = os.path.getmtime(f); y = yrs.setdefault(m.group(1), [0, 0, 0])
    y[0 if t < fix1 else 1 if t < fix2 else 2] += 1
out["years"] = dict(sorted(yrs.items()))

# ---- run snapshot
L = pd.read_csv("../data/detection_gpu/run_log.csv")
first = open("../data/detection_gpu/run.log").read()
tot = int(re.search(r"(\d+) station-days to do", first).group(1))
out["run"] = dict(total=tot, done=len(L), ok=int((L.status == "ok").sum()), detections=int(L.n.sum()),
                  last_day=str(L.tag.iloc[-1])[:8], started=time.strftime("%Y-%m-%d %H:%M UTC",
                  time.gmtime(time.time() - float(re.findall(r"(\d+)s elapsed", first)[-1]))),
                  snapshot=time.strftime("%Y-%m-%d %H:%M UTC", time.gmtime()),
                  rate=float(re.findall(r"([\d.]+) s/station-day", first)[-1]))
json.dump(out, open("../data/label_rules/gpu_rerun.json", "w"), separators=(",", ":"))
print({k: (v if k in ("match", "run", "years") else "...") for k, v in out.items()}, out["curves"]["maxdiff"],
      [(s["sta"], s["old_date"], len(s["old"]), len(s["new"]), s["exact"]) for s in strips])
