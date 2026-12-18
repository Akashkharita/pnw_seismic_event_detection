import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, "src/locate")
import amploc_fast as A
S = A.AmpLocSetup()
L = "/data/wsd01/ak287/locate/days"; U = "/data/wsd01/ak287/locate/uncert"
SUM = (46.8529, -121.7604)
xy = lambda la, lo: [round((lo - SUM[1]) * 111.32 * np.cos(np.radians(SUM[0])), 2), round((la - SUM[0]) * 110.57, 2)]
E = pd.read_csv(f"{U}/ref_errors.csv"); E = E[E.cls == "su"]
a = E[E.method == "amp_max_snr2"].set_index("id")[["evid", "err_km", "n_sta"]]
a["env_err"] = E[E.method == "enveloc"].set_index("id").err_km.reindex(a.index)
R = pd.read_csv(f"{U}/ref_pnsn.csv").set_index("evid")
K = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "day", "t_onset", "M"]).set_index("id")
a = a.join(K, how="left").sort_values("err_km")
print(a.err_km.describe().round(2).to_dict())
print(a[["err_km", "env_err", "n_sta", "day", "M"]].iloc[[5, 20, 40, 62, 80, 95, 110, 118]].to_string())
json.dump({"ids": a.index.tolist()}, open(os.path.join(sys.argv[1], "amp_refids.json"), "w"))
a.to_csv(os.path.join(sys.argv[1], "amp_ref.csv"))
