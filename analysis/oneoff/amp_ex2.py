import os, sys, json, numpy as np, pandas as pd
sys.path.insert(0, "src/locate")
import amploc_fast as A
SP = sys.argv[1]
S = A.AmpLocSetup()
L = "/data/wsd01/ak287/locate/days"; U = "/data/wsd01/ak287/locate/uncert"
SUM = (46.8529, -121.7604)
xy = lambda la, lo: [round(float((lo - SUM[1]) * 111.32 * np.cos(np.radians(SUM[0]))), 2), round(float((la - SUM[0]) * 110.57), 2)]
a = pd.read_csv(f"{SP}/amp_ref.csv").set_index("id")
R = pd.read_csv(f"{U}/ref_pnsn.csv").set_index("evid")
EX = ["v2_1336561", "v2_1490694", "v2_1482624", "v2_1398901", "v2_764285"]
print(S.latvec.shape, S.lonvec.shape, S.depvec, S.coarse_epi.shape, S.min_stas, S.restrict_slope)
out = {"sta": {}, "grid": dict(lat0=float(S.latvec[0]), lat1=float(S.latvec[-1]), lon0=float(S.lonvec[0]), lon1=float(S.lonvec[-1]),
        x0=xy(S.latvec[0], S.lonvec[0]), x1=xy(S.latvec[-1], S.lonvec[-1]), nlat=len(S.latvec), nlon=len(S.lonvec)), "ev": []}
for n in S.nslc:
    out["sta"][n.split(".")[1]] = xy(*S.sta[n][:2])
for i in EX:
    r = a.loc[i]; d = r.day
    loc = pd.read_csv(f"{L}/{d}/locations.csv").set_index("id").loc[i]
    am = pd.read_csv(f"{L}/{d}/amps.csv"); am = am[am.id == i]
    w = int(loc.amp_max_snr2_win)
    g = am[(am.win == w) & (am.freq == 6)].drop_duplicates("nslc")
    g = g[g.nslc.isin(S.sta_index)]
    gg = g[g.snr >= 2]
    fit = A.fit_window(gg.nslc.values, gg.amp.values, S, 6)
    # coarse R2 surface, best over depth
    idx = np.array([S.sta_index[n] for n in gg.nslc]); lnA = np.log(gg.amp.values)
    B = np.pi * 6 / (S.Q * S.beta)
    res, _, _ = A._ls_surface(S.coarse_epi[..., idx], S.sta_el[idx], lnA, S.depvec, B, S.min_stas, S.restrict_slope)
    r2 = res.max(-1)
    # fit line at the final location
    lat, lon, dep = fit["latitude"], fit["longitude"], fit["depth"]
    epi = A.epi_km(np.array([lat]), np.array([lon]), S.sta_lat[idx], S.sta_lon[idx])[0, 0]
    rr = np.sqrt(epi ** 2 + (dep + S.sta_el[idx]) ** 2)
    yv = lnA + B * rr; xv = np.log(rr)
    sl, ic = np.polyfit(xv, yv, 1)
    tw = pd.read_csv(f"{L}/{d}/amploc_windows.csv"); tw = tw[(tw.id == i) & tw.gated & (tw.freq == 6)].sort_values("win")
    p = R.loc[int(r.evid)]
    out["ev"].append(dict(id=i, date=d, M=round(float(r.M), 2), err=round(float(r.err_km), 2), env_err=None if pd.isna(r.env_err) else round(float(r.env_err), 2),
        win=w, pnsn=xy(p.lat, p.lon), amp=xy(loc.amp_max_snr2_lat, loc.amp_max_snr2_lon), fitxy=xy(lat, lon),
        env=xy(loc.enveloc_lat, loc.enveloc_lon) if pd.notna(loc.enveloc_lat) else None,
        st=[[n.split(".")[1], round(float(np.log10(v)), 3), round(float(s), 1), int(s >= 2)] for n, v, s in zip(g.nslc, g.amp, g.snr)],
        fit=dict(x=[round(float(v), 3) for v in xv], y=[round(float(v), 3) for v in yv], names=[n.split(".")[1] for n in gg.nslc],
                 slope=round(float(sl), 3), icpt=round(float(ic), 3), r2=round(float(fit["residual"]), 3), depth=round(float(dep), 1)),
        r2=[[int(round(v * 100)) for v in row] for row in r2],
        traj=[[int(t.win), *xy(t.latitude, t.longitude), round(float(np.log10(t.amplitude)), 2), int(t.n_sta)] for t in tw.itertuples()]))
    print(i, "stored", xy(loc.amp_max_snr2_lat, loc.amp_max_snr2_lon), "refit", xy(lat, lon), "r2", round(fit["residual"], 3), "n", len(gg), "of", len(g), "win", w, "slope", round(sl, 2), "traj", len(tw))
json.dump(out, open(f"{SP}/amp_ex.json", "w"), separators=(",", ":"))
print(os.path.getsize(f"{SP}/amp_ex.json"))
