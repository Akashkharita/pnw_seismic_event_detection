import sys, time; sys.path.insert(0, "src")
import pandas as pd, associate_catalog as A
V3 = "/data/wsd01/ak287/catalog_v3"
d = pd.read_pickle(f"{V3}/catalog/dets_2020.pkl"); t0 = pd.Timestamp("2020-07-28", tz="UTC").timestamp()
for rep in range(3):
    day = d[(d.tp >= t0 - 3600) & (d.tp < t0 + 86400 + 3600)].copy()
    a0 = time.time(); a = A.assoc(day); a1 = time.time(); a2, M, nq, nc = A.merge(a, f"{V3}/env", 1); a3 = time.time(); E, v = A.events(a2); a4 = time.time()
    print(f"rep {rep}: {len(day)} detections -> {len(E)} events; windows {a1-a0:.3f} s, merge+energy {a3-a1:.3f} s ({nc} pairs), vote+label {a4-a3:.3f} s, total {a4-a0:.3f} s", flush=True)
