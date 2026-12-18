"""All stations vs the 16 v3 stations: location error on the 197 real-location PNSN su (sta16_test)."""
import glob, json
import numpy as np, pandas as pd

T = "/data/wsd01/ak287/locate/sta16_test"
ref = pd.read_csv(f"{T}/ref.csv")
S = (46.85194, -121.76009); k = 111.32 * np.cos(np.radians(S[0]))
xy = lambda la, lo: ((lo - S[1]) * k, (la - S[0]) * 110.57)
rx, ry = xy(ref.lat, ref.lon); ref = ref.assign(rx=rx, ry=ry)
L = {r: pd.concat([pd.read_csv(f) for f in glob.glob(f"{T}/{r}/days/*/locations.csv")]) for r in ["all", "v3"]}
M = ["onset_median", "enveloc", "a4", "env_onset", "amp_max_snr2", "centroid_median"]
rng = np.random.default_rng(0)
out, rows = {}, []
for m in M:
    e = {}
    for r in ["all", "v3"]:
        x = ref.merge(L[r][["id", f"{m}_lat", f"{m}_lon"] + ([f"{m}_n_sta"] if f"{m}_n_sta" in L[r] else [])], on="id", how="left")
        ex, ey = xy(x[f"{m}_lat"], x[f"{m}_lon"])
        e[r] = pd.Series(np.hypot(ex - x.rx, ey - x.ry).to_numpy(), index=x.id)
    both = e["all"].notna() & e["v3"].notna()
    d = (e["v3"] - e["all"])[both].to_numpy()
    bs = [np.median(rng.choice(d, len(d))) for _ in range(2000)] if len(d) else [np.nan]
    r = dict(method=m, located_all=int(e["all"].notna().sum()), located_v3=int(e["v3"].notna().sum()), n_both=int(both.sum()),
             err50_all=round(float(e["all"][both].median()), 2), err50_v3=round(float(e["v3"][both].median()), 2),
             err90_all=round(float(e["all"][both].quantile(.9)), 2), err90_v3=round(float(e["v3"][both].quantile(.9)), 2),
             dmed=round(float(np.median(d)), 2), ci=[round(float(np.percentile(bs, 2.5)), 2), round(float(np.percentile(bs, 97.5)), 2)],
             worse_share=round(float((d > 0.5).mean()), 2), better_share=round(float((d < -0.5).mean()), 2))
    rows.append(r)
    out[m] = dict(all=e["all"].round(3).dropna().to_dict(), v3=e["v3"].round(3).dropna().to_dict())
print(f"{len(ref)} real-location PNSN su")
print(pd.DataFrame(rows).to_string(index=False))
json.dump(dict(summary=rows, errors=out), open(f"{T}/compare.json", "w"))
