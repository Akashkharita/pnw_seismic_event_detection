"""Real-event data for the AmpLoc book page (src/amploc.html): five PNSN-located reference events refitted with
amploc_fast, written into the page in place of __DATA__ (amploc.tpl.html -> amploc.html).

    ~/miniconda3/envs/surface/bin/python dashboard/book/src/amploc_data.py
Per event: station amplitudes and SNR in the chosen (strongest gated 6 Hz) window, the coarse-grid R² (best over depth),
the LS fit at the stored location, the other gated windows, and the PNSN / ENVELOC locations, in km from the summit.
"""
import os, sys, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); REPO = os.path.join(HERE, "..", "..", "..")
sys.path.insert(0, os.path.join(REPO, "src", "locate"))
import amploc_fast as A
L, U = "/data/wsd01/ak287/locate/days", "/data/wsd01/ak287/locate/uncert"
SUM = (46.8529, -121.7604)
EX = ["v2_1336561", "v2_1490694", "v2_1482624", "v2_1398901", "v2_764285"]     # good, better than median, median, worse, bad


def xy(la, lo):
    return [round(float((lo - SUM[1]) * 111.32 * np.cos(np.radians(SUM[0]))), 2), round(float((la - SUM[0]) * 110.57), 2)]


def main():
    S = A.AmpLocSetup()
    E = pd.read_csv(f"{U}/ref_errors.csv"); E = E[E.cls == "su"]
    a = E[E.method == "amp_max_snr2"].set_index("id")[["evid", "err_km"]]
    a["env_err"] = E[E.method == "enveloc"].set_index("id").err_km.reindex(a.index)
    a = a.join(pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "day", "M"]).set_index("id"))
    R = pd.read_csv(f"{U}/ref_pnsn.csv").set_index("evid")
    B = np.pi * 6 / (S.Q * S.beta)
    out = dict(sta={n.split(".")[1]: xy(*S.sta[n][:2]) for n in S.nslc}, el={n.split(".")[1]: round(S.sta[n][2], 3) for n in S.nslc},
               deps=S.depvec.round(2).tolist(), B6=float(B), ev=[],
               grid=dict(x0=xy(S.latvec[0], S.lonvec[0]), x1=xy(S.latvec[-1], S.lonvec[-1]), nlat=len(S.latvec), nlon=len(S.lonvec)))
    for i in EX:
        r = a.loc[i]; d = r.day
        loc = pd.read_csv(f"{L}/{d}/locations.csv").set_index("id").loc[i]
        am = pd.read_csv(f"{L}/{d}/amps.csv"); am = am[am.id == i]
        w = int(loc.amp_max_snr2_win)
        g = am[(am.win == w) & (am.freq == 6)].drop_duplicates("nslc"); g = g[g.nslc.isin(S.sta_index)]
        gg = g[g.snr >= 2]
        fit = A.fit_window(gg.nslc.values, gg.amp.values, S, 6)
        idx = np.array([S.sta_index[n] for n in gg.nslc]); lnA = np.log(gg.amp.values)
        res, _, _ = A._ls_surface(S.coarse_epi[..., idx], S.sta_el[idx], lnA, S.depvec, B, S.min_stas, S.restrict_slope)
        lat, lon, dep = fit["latitude"], fit["longitude"], fit["depth"]
        epi = A.epi_km(np.array([lat]), np.array([lon]), S.sta_lat[idx], S.sta_lon[idx])[0, 0]
        rr = np.sqrt(epi ** 2 + (dep + S.sta_el[idx]) ** 2); xv, yv = np.log(rr), lnA + B * rr
        sl, ic = np.polyfit(xv, yv, 1)
        tw = pd.read_csv(f"{L}/{d}/amploc_windows.csv"); tw = tw[(tw.id == i) & tw.gated & (tw.freq == 6)].sort_values("win")
        p = R.loc[int(r.evid)]
        out["ev"].append(dict(id=i, date=d, M=round(float(r.M), 2), err=round(float(r.err_km), 2),
            env_err=None if pd.isna(r.env_err) else round(float(r.env_err), 2), win=w, pnsn=xy(p.lat, p.lon),
            amp=xy(loc.amp_max_snr2_lat, loc.amp_max_snr2_lon), env=xy(loc.enveloc_lat, loc.enveloc_lon) if pd.notna(loc.enveloc_lat) else None,
            st=[[n.split(".")[1], round(float(np.log10(v)), 3), round(float(s), 1), int(s >= 2)] for n, v, s in zip(g.nslc, g.amp, g.snr)],
            fit=dict(slope=round(float(sl), 3), icpt=round(float(ic), 3), r2=round(float(fit["residual"]), 3), depth=round(float(dep), 1)),
            r2=[[int(round(v * 100)) for v in row] for row in res.max(-1)],
            traj=[[int(t.win), *xy(t.latitude, t.longitude), round(float(np.log10(t.amplitude)), 2), int(t.n_sta)] for t in tw.itertuples()]))
        assert xy(lat, lon) == xy(loc.amp_max_snr2_lat, loc.amp_max_snr2_lon), i          # refit = stored location
    s = open(os.path.join(HERE, "amploc.tpl.html")).read().replace("__DATA__", json.dumps(out, separators=(",", ":")))
    open(os.path.join(HERE, "amploc.html"), "w").write(s)
    print("wrote amploc.html,", len(out["ev"]), "events")


if __name__ == "__main__":
    main()
