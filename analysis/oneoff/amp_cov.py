import os, numpy as np, pandas as pd
from multiprocessing import Pool
L = "/data/wsd01/ak287/locate/days"
C = ["id", "amp_max_lat", "amp_max_snr2_lat", "amp_max_snr2_win", "amp_max_snr2_n_sta", "amp_max_snr2_gap_deg", "amp_max_win", "enveloc_lat", "onset_median_lat"]
def one(d):
    f = os.path.join(L, d, "locations.csv")
    if not os.path.exists(f): return None
    x = pd.read_csv(f, usecols=lambda c: c in C)
    return x
with Pool(16) as p:
    G = pd.concat([x for x in p.imap(one, sorted(os.listdir(L)), chunksize=30) if x is not None])
K = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label", "M", "network_era"])
G = K.merge(G, on="id", how="left")
for lab in ["su", "eq", "px"]:
    g = G[G.label == lab]
    print(lab, len(g), "amp_max", round(g.amp_max_lat.notna().mean(), 3), "amp_max_snr2", round(g.amp_max_snr2_lat.notna().mean(), 3),
          "enveloc", round(g.enveloc_lat.notna().mean(), 3), "onset_median", round(g.onset_median_lat.notna().mean(), 3))
s = G[G.label == "su"]
print("snr2 by M:", s.groupby(pd.cut(s.M, [-2, 0, 0.5, 1, 1.5, 5]), observed=True).amp_max_snr2_lat.apply(lambda v: round(v.notna().mean(), 3)).to_dict())
print("snr2 by era:", s.groupby("network_era").amp_max_snr2_lat.apply(lambda v: round(v.notna().mean(), 3)).to_dict())
print("strongest win (gated):", s.amp_max_snr2_win.value_counts(normalize=True).sort_index().round(3).to_dict())
print("n_sta gated median", s.amp_max_snr2_n_sta.median(), "gap median", s.amp_max_snr2_gap_deg.median())
