import os, numpy as np, pandas as pd
from multiprocessing import Pool
D = "/data/wsd01/ak287/cluster_v3/wave_multi"
def f(p):
    try:
        z = np.load(os.path.join(D, p), allow_pickle=True)
        return [(str(s), str(c), str(z["start"])[:10], float(fs)) for s, c, fs in zip(z["stations"], z["channel"], z["fs"])]
    except Exception: return []
with Pool(16) as pl: r = pl.map(f, sorted(os.listdir(D)), chunksize=200)
T = pd.DataFrame([x for y in r for x in y], columns=["sta", "cha", "day", "fs"])
T["day"] = pd.to_datetime(T.day)
print(T.groupby(["sta", "cha", "fs"]).day.agg(["min", "max", "size"]).to_string())
