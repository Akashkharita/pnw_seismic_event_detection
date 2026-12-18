import numpy as np, pandas as pd
P = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
P["t0"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
P = P[(P.t0 >= "2010-01-01") & (P.t0 < "2026-01-01")].reset_index(drop=True)
print(P[P.etype == "su"][["lat", "lon", "dist"]].describe().round(2))
P["tt"] = np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0)
m = pd.read_parquet("/home/ak287/pnw_seismic_event_detection/data/master_catalog.parquet", columns=["rounded_start"])
tc = np.sort(pd.to_datetime(m.rounded_start, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
exp = P.t0.astype("int64").to_numpy() / 1e9 + P.tt.to_numpy()
B = np.arange(-400, 401, 10)
def prof(sel):
    e = exp[sel]; H = np.zeros(len(B) - 1)
    i0, i1 = np.searchsorted(tc, e - 400), np.searchsorted(tc, e + 400)
    for k in range(len(e)): H += np.histogram(tc[i0[k]:i1[k]] - e[k], bins=B)[0]
    H /= sel.sum(); c = B[:-1] + 5
    bg = H[(np.abs(c) >= 250)].mean()
    return c, H - bg, bg
for lab, sel in [("eq 0-20", (P.etype == "eq") & (P.dist <= 20)), ("eq 20-75", (P.etype == "eq") & P.dist.between(20, 75)), ("eq 75-100", (P.etype == "eq") & (P.dist > 75)),
                 ("px 20-100", P.etype == "px"), ("su", P.etype == "su")]:
    c, ex, bg = prof(sel.to_numpy())
    pk = (c >= -150) & (c <= 50)
    print(f"\n{lab}: n {sel.sum()} bg/10s {bg:.3f}  excess -150..+50 = {ex[pk].sum():.3f}  excess -90..0 = {ex[(c>=-90)&(c<=0)].sum():.3f}")
    print(" ".join(f"{int(a)}:{b:+.2f}" for a, b in zip(c, ex) if -200 <= a <= 100))
