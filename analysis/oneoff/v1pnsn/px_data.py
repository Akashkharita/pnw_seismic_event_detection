import json, numpy as np, pandas as pd
tz = "America/Los_Angeles"
def clk(t):
    lt = pd.to_datetime(t, utc=True, format="ISO8601").dt.tz_convert(tz)
    return dict(n=int(len(lt)), hour=lt.dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0).round(5).tolist(),
                wday=lt.dt.dayofweek.value_counts(normalize=True).reindex(range(7), fill_value=0).round(5).tolist(),
                day=float(lt.dt.hour.between(8, 17).mean()), weekday=float((lt.dt.dayofweek < 5).mean()),
                work=float((lt.dt.hour.between(8, 17) & (lt.dt.dayofweek < 5)).mean()))
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start", "most_common_class"])
e = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/catalog_output/enveloc_located_all.csv", usecols=["rounded_start", "most_common_class", "dist_from_summit_km", "enveloc_latitude", "enveloc_longitude"])
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv"); P = P[(P.t >= "2010-01-01") & (P.t < "2026-01-01")]
pp = P[P.etype == "px"]
epx = e[e.most_common_class == "px"]
D = dict(pnsn_px=clk(pp.t), v1_px=clk(m[m.most_common_class == "px"].rounded_start), v1_px_summit=clk(epx[epx.dist_from_summit_km <= 5].rounded_start),
         v1_su=clk(m[m.most_common_class == "su"].rounded_start))
D["pnsn_px_xy"] = pp[["lat", "lon", "dist"]].round(4).values.tolist()
D["v1_px_xy"] = epx[["enveloc_latitude", "enveloc_longitude"]].round(4).values.tolist()
D["v1_px_dist"] = dict(n=len(epx), within5=int((epx.dist_from_summit_km <= 5).sum()), median=float(epx.dist_from_summit_km.median()))
D["pnsn_px_dist"] = dict(n=len(pp), min=float(pp.dist.min()), median=float(pp.dist.median()), within20=int((pp.dist <= 20).sum()))
json.dump(D, open("px_data.json", "w"))
for k in ["pnsn_px", "v1_px", "v1_px_summit", "v1_su"]: print(k, D[k]["n"], round(D[k]["day"], 3), round(D[k]["weekday"], 3), round(D[k]["work"], 3))
print(D["v1_px_dist"], D["pnsn_px_dist"])
# mixing: share of v1 px that can be blasts, with v1 su as the no-blast baseline
b, s, x = D["pnsn_px"], D["v1_su"], D["v1_px"]
for k in ["day", "weekday", "work"]: print(k, "blast share", round((x[k] - s[k]) / (b[k] - s[k]), 3))
