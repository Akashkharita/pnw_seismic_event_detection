import os, sys, io, urllib.request, numpy as np, pandas as pd
sys.path.insert(0, "src/retrain")
from sklearn.ensemble import HistGradientBoostingClassifier
from event_net import event_feats
O = "/data/wsd01/ak287/relabel"; CL = ["eq", "px", "su"]
f = event_feats("/data/wsd01/ak287/event_net", "v13")
cols = [c for c in f if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det", "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
tr = f[f.split == "train"]; y = tr.cls.map(CL.index)
clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
days = ["2022-01-17", "2022-01-18", "2022-01-19", "2022-01-20", "2022-01-21", "2024-06-15"]
E = []
for d in days:
    e = event_feats(f"{O}/days/{d}", "v13"); e["new"] = np.array(CL)[clf.predict(e[cols])]; e["day"] = d; E.append(e)
E = pd.concat(E, ignore_index=True); E["tref"] = pd.to_datetime(E.tref, utc=True, format="ISO8601")
C = []
for d in days:
    s, e = pd.Timestamp(d) - pd.Timedelta("1h"), pd.Timestamp(d) + pd.Timedelta("25h")
    u = (f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime={s:%Y-%m-%dT%H:%M:%S}&endtime={e:%Y-%m-%dT%H:%M:%S}"
         "&latitude=46.853&longitude=-121.760&maxradiuskm=150&minmagnitude=-2")
    C.append(pd.read_csv(io.StringIO(urllib.request.urlopen(u, timeout=60).read().decode())))
C = pd.concat(C).drop_duplicates("id"); C["time"] = pd.to_datetime(C.time, utc=True)
lat0, lon0 = np.radians(46.853), np.radians(-121.760)
C["dist_km"] = 6371 * np.arccos(np.clip(np.sin(lat0)*np.sin(np.radians(C.latitude)) + np.cos(lat0)*np.cos(np.radians(C.latitude))*np.cos(np.radians(C.longitude) - lon0), -1, 1))
print("ComCat events (<=150 km) on these days:", len(C), C.type.value_counts().to_dict())
# match: tref (onset at the stations) within -10..+40 s of origin
E = E.sort_values("tref"); C = C.sort_values("time")
m = pd.merge_asof(E, C[["time", "type", "mag", "depth", "dist_km", "id"]].rename(columns={"id": "cc_id"}), left_on="tref", right_on="time",
                  direction="nearest", tolerance=pd.Timedelta("40s"))
m["cc"] = np.where(m.cc_id.isna(), "no ComCat", m.type)
print("\nall events: catalog_v2 label x new label, split by ComCat match")
print(pd.crosstab([m.cc, m.v2_label], m.new, margins=True).to_string())
print("\nv2 eq called su, by ComCat match: n10 median / n_sta median")
x = m[(m.v2_label == "eq")]
print(x.groupby(["cc", "new"]).agg(n=("id", "size"), n10=("n_snr10", "median"), n_sta=("n_sta", "median"), top_d=("top_d_summit", "median")).round(1).to_string())
mm = m[m.cc == "earthquake"]
print("\nComCat earthquakes matched, new label by distance:")
print(pd.crosstab(pd.cut(mm.dist_km, [0, 10, 30, 60, 150]), mm.new).to_string())
print("ComCat eq not matched to any v2 event:", len(C[C.type == "earthquake"]) - mm.cc_id.nunique())
m.to_csv("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/eq_su_comcat.csv", index=False)
