import json, numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
reg = ((P.etype == "eq") & (P.dist <= 75)) | ((P.etype == "px") & (P.dist <= 100)) | ((P.etype == "su") & (P.dist <= 20))
P = P[reg].copy()
exp = pd.to_datetime(P.t0, utc=True, format="ISO8601").values.astype("datetime64[ns]").astype("int64") / 1e9 + P.tt.to_numpy()
def tsec(s): return pd.to_datetime(s, utc=True, format="ISO8601").values.astype("datetime64[ns]").astype("int64") / 1e9
v1 = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start", "most_common_class"])
v1 = v1.assign(t=tsec(v1.rounded_start), lab=v1.most_common_class).sort_values("t")
L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "tref"]]
lab = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "label", "local_hour", "weekday", "lat"]).set_index("id")
L["t"] = tsec(L.tref); L["lab"] = L.id.map(lab.label).replace({"noise": "other", "far_eq": "other"}); v2 = L.sort_values("t")
def run(C, lo, hi, aim):
    tc, lb = C.t.to_numpy(), C.lab.to_numpy()
    def m(e):
        i0, i1 = np.searchsorted(tc, e + lo), np.searchsorted(tc, e + hi, side="right"); out = np.array([None] * len(e), dtype=object)
        for k in np.where(i1 > i0)[0]: out[k] = lb[i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - e[k] - aim)))]
        return out
    real = m(exp); sh = [m(exp + s) for s in (-3600, -1800, 1800, 3600)]
    res = {}
    for c in ["su", "eq", "px"]:
        k = (P.etype == c).to_numpy(); n = k.sum()
        obs = np.mean([x is not None for x in real[k]]); ch = np.mean([np.mean([x is not None for x in s_[k]]) for s_ in sh])
        found = (obs - ch) / (1 - ch)
        labs = ["su", "eq", "px", "other"]
        cr = np.array([np.sum(real[k] == l) for l in labs], float); cs = np.mean([[np.sum(s_[k] == l) for l in labs] for s_ in sh], axis=0)
        corr = np.clip(cr - (1 - found) * cs, 0, None); share = corr / corr.sum()
        res[c] = dict(n=int(n), found=float(found), chance=float(ch), right=float(share[labs.index(c)]), shares=dict(zip(labs, map(float, share))))
    return res
R1 = run(v1, -110, 0, -45); R2 = run(v2, -15, 30, 0)
work = lambda h, w: float(((h >= 8) & (h < 18) & (w < 5)).mean())
v1px = v1[v1.lab == "px"]; lt = pd.to_datetime(v1px.rounded_start, utc=True, format="ISO8601").dt.tz_convert("US/Pacific")
pn = P[(P.etype == "px")]; pt = pd.to_datetime(pn.t0, utc=True, format="ISO8601").dt.tz_convert("US/Pacific")
c2 = lab[lab.label == "px"]
out = dict(v1=R1, v2=R2, work=dict(v1=work(lt.dt.hour, lt.dt.weekday), v2=work(c2.local_hour, c2.weekday), pnsn=work(pt.dt.hour, pt.dt.weekday)),
           n_events=dict(v1=int(len(v1)), v2=int(len(v2))), v1_px=int(len(v1px)), v2_px=int(len(c2)))
json.dump(out, open("/tmp/claude-39222/-home-ak287-pnw-seismic-event-detection/b2484267-f272-4f15-8ade-522affa109ca/scratchpad/v1pnsn/v1v2.json", "w"), indent=1)
print(json.dumps(out, indent=1))
