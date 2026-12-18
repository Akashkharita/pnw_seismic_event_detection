import pandas as pd, numpy as np, glob, os, sys
sys.path.insert(0, "src/subtype"); import loud_infra as LI
O = "/data/wsd01/ak287/subtype/infra_scan/loud8"
L = pd.read_csv(f"{O}/locs.csv"); L = L[L.ok == True]
L = L[(L.n_baz >= 2) & (L.area_km2 <= 10) & L.lat.between(46.742, 46.968) & L.lon.between(-121.928, -121.592)].set_index("id")
E = pd.read_csv(f"{O}/events.csv").set_index("id"); L["t"] = pd.to_datetime(E.t0, utc=True)
M = ["a4", "analyst", "env_onset", "enveloc", "onset_median", "env_peak", "env_centroid", "amp_max_snr2", "centroid_median", "amp_first", "amp_max"]
rows = []
for day in sorted(L.t.dt.strftime("%Y-%m-%d").unique()):
    f = f"/data/wsd01/ak287/locate_v3fix/days/{day}/locations.csv"
    if not os.path.exists(f):
        f = f"/data/wsd01/ak287/locate_v3/days/{day}/locations.csv"
    if not os.path.exists(f):
        continue
    X = pd.read_csv(f); X["id"] = [i if str(i).startswith("v2_") else f"v2_{i}" for i in X.id]; rows.append(X[X.id.isin(L.index)])
X = pd.concat(rows).drop_duplicates("id").set_index("id"); print("matched", len(X), "of", len(L))
res = {}
for m in M:
    if f"{m}_lat" not in X:
        continue
    d = LI.km(X[f"{m}_lat"], X[f"{m}_lon"], L.lat.reindex(X.index), L.lon.reindex(X.index)).dropna()
    rz = np.hypot((X[f"{m}_lon"] - LI.SUM[1]) * LI.KX, (X[f"{m}_lat"] - LI.SUM[0]) * 111.2)
    res[m] = dict(n=len(d), med_km=round(d.median(), 2), p75=round(d.quantile(.75), 2), seis_r_summit=round(rz[d.index].median(), 2))
ri = np.hypot((L.lon - LI.SUM[1]) * LI.KX, (L.lat - LI.SUM[0]) * 111.2)
print(pd.DataFrame(res).T.to_string()); print("infra fix median distance from summit", round(ri.median(), 2))
# paired: same events with both onset_median and centroid_median/env_peak
for a, b in [("onset_median", "env_peak"), ("onset_median", "centroid_median"), ("onset_median", "enveloc"), ("a4", "env_peak")]:
    k = X[[f"{a}_lat", f"{b}_lat"]].dropna().index
    da = LI.km(X.loc[k, f"{a}_lat"], X.loc[k, f"{a}_lon"], L.lat[k], L.lon[k]); db = LI.km(X.loc[k, f"{b}_lat"], X.loc[k, f"{b}_lon"], L.lat[k], L.lon[k])
    from scipy.stats import wilcoxon
    print(f"paired n {len(k)}: {a} {da.median():.2f} vs {b} {db.median():.2f} km, {b} closer in {(db < da).mean():.2f}, p {wilcoxon(da, db).pvalue:.3f}")
# elevation: is infra lower than seismic onset location, and peak location lower than onset?
