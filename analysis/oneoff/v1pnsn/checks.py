import json, numpy as np, pandas as pd
SP = "/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad"
R = json.load(open("v1_pnsn.json"))
tz = "America/Los_Angeles"
def clock(t):
    lt = pd.to_datetime(t, utc=True, format="ISO8601").dt.tz_convert(tz)
    h = lt.dt.hour.value_counts(normalize=True).reindex(range(24), fill_value=0)
    return dict(n=int(len(lt)), day=round(float(lt.dt.hour.between(8, 17).mean()), 3), weekday=round(float((lt.dt.dayofweek < 5).mean()), 3),
                hour=[round(float(v), 4) for v in h])
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start", "most_common_class"])
e = pd.read_csv("/home/ak287/pnw_seismic_event_detection/data/catalog_output/enveloc_located_all.csv", usecols=["rounded_start", "most_common_class", "dist_from_summit_km"])
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv"); P = P[(P.t >= "2010-01-01") & (P.t < "2026-01-01")]
epx = e[e.most_common_class == "px"]
C = dict(
    pnsn=[R[k] for k in ["eq 0-20 km", "eq 20-75 km", "su 0-20 km", "px 20-100 km"]],
    pnsn_su_n=R["pnsn_su_n"],
    clocks=dict(pnsn_px=clock(P[P.etype == "px"].t), v1_px=clock(m[m.most_common_class == "px"].rounded_start),
                v1_px_summit=clock(epx[epx.dist_from_summit_km <= 5].rounded_start), v1_su=clock(m[m.most_common_class == "su"].rounded_start)),
    px_loc=dict(n=int(len(epx)), within5=int((epx.dist_from_summit_km <= 5).sum()), within2=int((epx.dist_from_summit_km <= 2).sum()),
                median=round(float(epx.dist_from_summit_km.median()), 2)),
)
x = pd.read_parquet(f"{SP}/v1_locstatus.parquet")
x["ns"] = x.num_stations.clip(upper=8)
C["why"] = dict(
    by_nsta={c: [round(float((g.location_status == "located").mean()), 3) for _, g in x[x.most_common_class == c].groupby("ns")] for c in ["su", "px"]},
    nsta_share={c: [round(float(v), 3) for v in x[x.most_common_class == c].ns.value_counts(normalize=True).sort_index()] for c in ["su", "px"]},
    located={c: round(float((x[x.most_common_class == c].location_status == "located").mean()), 3) for c in ["su", "px"]},
    fail_su=dict(lt3=round(float((x[(x.most_common_class == "su") & (x.location_status != "located")].n_traces_used.fillna(0) < 3).mean()), 3)),
    fail_px=dict(lt3=round(float((x[(x.most_common_class == "px") & (x.location_status != "located")].n_traces_used.fillna(0) < 3).mean()), 3)),
)
json.dump(C, open("checks.json", "w"), separators=(",", ":"))
print(json.dumps({k: v for k, v in C.items() if k != "clocks"}, indent=0)[:1500])
print({k: (v["n"], v["day"], v["weekday"]) for k, v in C["clocks"].items()})
