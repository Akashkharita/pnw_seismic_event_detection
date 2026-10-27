# Compare daily_detection_gpu.py output with the original logs for the same days.
#   python compare_detection_gpu.py ../data/detection_gpu_test/2019-07
import sys, glob, os, numpy as np, pandas as pd
new_dir = sys.argv[1]; old_root = sys.argv[2] if len(sys.argv) > 2 else "../logs/mt_rainier_detections"
N = []
for f in glob.glob(f"{new_dir}/*_events.csv"):
    tag = os.path.basename(f).split("_", 1)[1].replace("_events.csv", "")
    d = pd.read_csv(f); d["tag"] = tag; N.append(d)
N = pd.concat(N); tags = sorted(set(os.path.basename(f).split("_", 1)[1].replace("_events.csv", "") for f in glob.glob(f"{new_dir}/*_events.csv")))
old_files = [f for t in tags for f in glob.glob(f"{old_root}/{t}/*_events.csv")]
O = pd.concat([pd.read_csv(f).assign(tag=f.split("/")[-2]) for f in old_files])
print("days", len(tags), "| new csv files", len(glob.glob(f"{new_dir}/*_events.csv")), "| old csv files", len(old_files))
key = ["network", "station", "class", "start_time", "end_time"]
for d in (N, O):
    for c in ("start_time", "end_time"): d[c] = pd.to_datetime(d[c]).dt.round("1s").astype(str)
m = N.merge(O, on=key, how="outer", suffixes=("_new", "_old"), indicator=True)
print("detections: new", len(N), "old", len(O))
print(m["_merge"].value_counts().to_string())
b = m[m._merge == "both"]
print("matched: max |d max_prob|", float((b.max_prob_new - b.max_prob_old).abs().max()), " mean |d auc|", float((b.auc_new - b.auc_old).abs().mean()))
u = m[m._merge != "both"]
print("unmatched by network:"); print(u.groupby(["network", "_merge"]).size().to_string())
print("unmatched max_prob (median):", float(u.max_prob_new.fillna(u.max_prob_old).median()))
