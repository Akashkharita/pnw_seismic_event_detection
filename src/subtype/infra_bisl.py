"""BISL pilot (13 Dec 2026, Wes 11 Dec): do infrasound locations still pull W/NW once the array geometry is handled by
Bayesian Infrasonic Source Localization (infrapy.event.bisl), and does its error ellipse cover the true source?

Events (infra_fstat events.csv and wave/, no new fetch):
  ref   Rainier references that make sound (rockfall, ice fall, debris flow, summit LF); truth = reference location
  scan  random su of the infra scan with an array detection in the acoustic window at >= 2 sites (any back azimuth, so
        the selection does not use the location); truth = catalog seismic location (~2 km)

  dets    (infrapy env) infra_fstat's Bartlett FK + run_fd per site, keeping every detection (time, back azimuth, trace
          velocity, F) and the array centre -> bisl/dets/<id>.json
  locate  (infrapy env) per site the strongest detection with trace velocity 280-450 m/s inside s_t + d_summit / C_AIR
          + WIN_PICK (d_summit = site-to-summit distance: the pick does not use the event location); with >= 2 sites:
            bisl_az    BISL on back azimuths only
            bisl_t     BISL on back azimuths + arrival times, local celerity (1/C_LOC +- RCEL_SD s/km, one component in
                       place of infrapy's global mix), origin time within s_t +- 30 s
            lsq        least-squares crossing of the back-azimuth lines (baseline, same picks)
          on a LAT x LON grid at RES deg -> bisl/locate.parquet
  report  (surface env) error vs truth, E/N bias, share of truths inside the BISL 90% ellipse, by kind and site count
  ~/miniconda3/envs/infrapy/bin/python src/subtype/infra_bisl.py dets|locate
  ~/miniconda3/envs/surface/bin/python src/subtype/infra_bisl.py report
"""
import os, sys, json, warnings
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
F = "/data/wsd01/ak287/subtype/infra_scan/fstat"
O = "/data/wsd01/ak287/subtype/infra_scan/bisl"
SUM = (46.8529, -121.7604)
SOUND = ["rockfall", "ice fall", "debris flow", "summit LF"]
WIN_PICK, VEL = (-30.0, 40.0), (280.0, 450.0)
C_LOC, RCEL_SD = 0.335, 0.3
LAT, LON, RES = (46.55, 47.15), (-122.20, -121.35), 0.005
CHI2_90 = 4.605                                   # 2-dof chi-square, 90%


def km_xy(lat, lon, lat0=SUM[0], lon0=SUM[1]):
    return (np.asarray(lon) - lon0) * 111.19 * np.cos(np.radians(lat0)), (np.asarray(lat) - lat0) * 111.19


def events():
    E = pd.read_csv(f"{F}/events.csv")
    S = pd.read_parquet(f"{F}/sites.parquet")
    n_any = S.groupby("id").any_0.sum()
    scan = E[(E.kind == "scan") & E.id.map(n_any).fillna(0).ge(2)]
    return pd.concat([E[(E.kind == "ref") & E.cls.isin(SOUND)], scan], ignore_index=True)


# ---------------------------------------------------------------- dets (infrapy env)
def _dets_one(r):
    import obspy
    from infrapy.detection import beam
    import infra_fstat as IF
    warnings.filterwarnings("ignore")
    p, q = f"{F}/wave/{r['id']}.npz", f"{O}/dets/{r['id']}.json"
    if os.path.exists(q) or not os.path.exists(p):
        return r["id"]
    sites = np.load(p, allow_pickle=True)["sites"].item(); out = []
    baz_vals, vel_vals = np.arange(-180.0, 180.0, 2.0), np.array([300.0, 320, 340, 360, 380, 400, 450, 500])
    for sta, s in sites.items():
        st = obspy.Stream()
        for k, x in enumerate(s["x"][:IF.MAX_EL]):
            st.append(obspy.Trace(x.astype(np.float64), header=dict(network="CC", station=sta, location=f"{k:02d}", channel="BDF",
                                                                   sampling_rate=s["fs"], starttime=obspy.UTCDateTime(0))))
        ll = [list(v) for v in s["ll"][:IF.MAX_EL]]; n_el = len(ll)
        st.detrend("demean").filter("bandpass", freqmin=IF.BAND[0], freqmax=min(IF.BAND[1], 0.45 * s["fs"]), corners=4, zerophase=True)
        try:
            times, peaks = beam.run_fk(st, ll, IF.BAND, IF.WIN_S, IF.SUB_S, IF.STEP_S, "bartlett", baz_vals, vel_vals, None, 1, 1, verbose=False)
        except Exception:
            continue
        tc = (times - np.datetime64("1970-01-01T00:00:00")).astype("timedelta64[ms]").astype(float) / 1000 - IF.PRE
        noise = peaks[(tc >= -115) & (tc < -20), 2]
        if len(noise) < 20:
            continue
        TB = IF.WIN_S * (IF.BAND[1] - IF.BAND[0])
        thr = beam.calc_det_thresh(noise, IF.P_VAL, TB, n_el)
        dets = beam.run_fd(times, peaks, 3600.0, TB, n_el, det_p_val=IF.P_VAL, min_seq=IF.MIN_SEQ, back_az_lim=IF.BAZ_LIM, fixed_thresh=thr)
        D_ = [[(d_[0] - np.datetime64("1970-01-01T00:00:00")).astype("timedelta64[ms]").astype(float) / 1000 - IF.PRE,
               float(d_[3]), float(d_[4]), float(d_[5])] for d_ in dets]
        out.append(dict(sta=sta, lat=float(np.mean([v[0] for v in ll])), lon=float(np.mean([v[1] for v in ll])), n_el=n_el,
                        thr=float(thr), dets=D_))
    json.dump(out, open(q + ".tmp", "w")); os.replace(q + ".tmp", q)
    return r["id"]


def dets():
    from multiprocessing import Pool
    os.makedirs(f"{O}/dets", exist_ok=True)
    E = events(); E.to_csv(f"{O}/events.csv", index=False)
    print(E.groupby(["kind", "cls"]).size().to_dict(), flush=True)
    with Pool(24, maxtasksperchild=20) as pool:
        for i, k in enumerate(pool.imap_unordered(_dets_one, E.to_dict("records"))):
            if i % 50 == 0:
                print(f"dets {i}/{len(E)}", flush=True)
    print("DETS_DONE", flush=True)


# ---------------------------------------------------------------- locate (infrapy env)
def _pick(r, sites):
    import infra_fstat as IF
    P = []
    for s in sites:
        d_sum = np.hypot(*km_xy(s["lat"], s["lon"]))
        exp = r["s_t"] + d_sum / IF.C_AIR
        c = [d for d in s["dets"] if WIN_PICK[0] <= d[0] - exp <= WIN_PICK[1] and VEL[0] <= d[2] <= VEL[1]]
        if c:
            t_, b_, v_, f_ = max(c, key=lambda z: z[3])
            P.append(dict(sta=s["sta"], lat=s["lat"], lon=s["lon"], n_el=s["n_el"], t=t_, baz=b_, vel=v_, F=f_))
    return P


def _lsq(P):
    """point minimising the squared perpendicular distances to the back-azimuth lines (km grid around the summit)."""
    A, b = np.zeros((2, 2)), np.zeros(2)
    for p in P:
        x0, y0 = km_xy(p["lat"], p["lon"]); th = np.radians(p["baz"]); n = np.array([np.cos(th), -np.sin(th)])  # normal to (sin, cos)
        A += np.outer(n, n); b += n * (n @ np.array([x0, y0]))
    if abs(np.linalg.det(A)) < 1e-6:
        return np.nan, np.nan
    x, y = np.linalg.solve(A, b)
    return SUM[0] + y / 111.19, SUM[1] + x / (111.19 * np.cos(np.radians(SUM[0])))


def _bisl_az(D):
    """infrapy bisl.run without origin times, re-done here: bisl.run takes the MaP index from the stacked
    (lon, lat, pdf) array instead of the pdf, so it fails (IndexError) or returns a wrong MaP. Same grid, pdf and moments."""
    from scipy.integrate import simpson
    from infrapy.event import bisl
    lat_g, lon_g, _, _ = bisl.build_grid(D, ll_corner=(LAT[0], LON[0]), ur_corner=(LAT[1], LON[1]), latlon_resol=RES, include_tms=False)
    lat_v, lon_v = np.sort(np.unique(lat_g)), np.sort(np.unique(lon_g))
    pdf = np.array([d.az_pdf(lat_g, lon_g) for d in D]).prod(axis=0)
    s2 = lambda v: simpson(simpson(v, x=lon_v), x=lat_v)
    w = pdf * np.cos(np.radians(lat_g)); w = w / s2(w)
    la, lo = s2(lat_g * w), s2(lon_g * w)
    az, _, dist = bisl.sph_proj.inv(lo * np.ones_like(lon_g), la * np.ones_like(lat_g), lon_g, lat_g)
    dx, dy = dist / 1000 * np.sin(np.radians(az)), dist / 1000 * np.cos(np.radians(az))
    sx, sy = np.sqrt(s2(dx ** 2 * w)), np.sqrt(s2(dy ** 2 * w))
    i = np.argmax(pdf)
    return dict(lat_mean=la, lon_mean=lo, EW_stdev=sx, NS_stdev=sy, covar=s2(dx * dy * w) / (sx * sy),
                lat_MaP=lat_g.flatten()[i], lon_MaP=lon_g.flatten()[i])


def locate():
    from obspy import UTCDateTime
    from infrapy.event import bisl
    from infrapy.propagation import likelihoods as LK, infrasound as IS
    warnings.filterwarnings("ignore")
    E = pd.read_csv(f"{O}/events.csv"); rows = []
    for r in E.to_dict("records"):
        q = f"{O}/dets/{r['id']}.json"
        if not os.path.exists(q):
            continue
        P = _pick(r, json.load(open(q)))
        row = dict(id=r["id"], kind=r["kind"], cls=r["cls"], lat=r["lat"], lon=r["lon"], n_sites=len(P),
                   sites=",".join(p["sta"] for p in P), picks=json.dumps(P))
        if len(P) >= 2:
            row["lsq_lat"], row["lsq_lon"] = _lsq(P)
            t0 = UTCDateTime(pd.Timestamp(r["t0"]).to_pydatetime())
            for name, use_t in [("bisl_az", False), ("bisl_t", True)]:
                if use_t:
                    IS.canon_rcel_wts[:] = [1.0, 0.0, 0.0]; IS.canon_rcel_mns[:] = 1.0 / C_LOC; IS.canon_rcel_vrs[:] = RCEL_SD
                D = [LK.InfrasoundDetection(p["lat"], p["lon"], (t0 + p["t"]) if use_t else UTCDateTime("9999-12-31T00:00:00"),
                                            p["baz"], p["F"], p["n_el"]) for p in P]
                tl = [np.datetime64((t0 + r["s_t"] - 30).datetime), np.datetime64((t0 + r["s_t"] + 30).datetime)]
                try:
                    R = bisl.run(D, ll_corner=(LAT[0], LON[0]), ur_corner=(LAT[1], LON[1]), latlon_resol=RES,
                                 tm_lims=tl, tm_resol=1.0, verbose=False, show_prog=False) if use_t else _bisl_az(D)
                except Exception as e:
                    print(r["id"], name, "error", e, flush=True); continue
                row.update({f"{name}_{k}": float(R[k]) for k in ["lat_mean", "lon_mean", "EW_stdev", "NS_stdev", "covar", "lat_MaP", "lon_MaP"]})
        rows.append(row)
        if len(rows) % 25 == 0:
            print(f"locate {len(rows)}/{len(E)}", flush=True)
    pd.DataFrame(rows).to_parquet(f"{O}/locate.parquet", index=False)
    print(len(rows), "events; LOCATE_DONE", flush=True)


# ---------------------------------------------------------------- report (surface env)
def report():
    L = pd.read_parquet(f"{O}/locate.parquet"); L = L[L.n_sites >= 2].copy()
    L["grp"] = np.where(L.kind == "ref", "ref sound", "scan su")
    tx, ty = km_xy(L.lat, L.lon)
    print(L.groupby("grp").size().to_dict(), "events with >= 2 sites")
    for m in ["lsq", "bisl_az_lat_mean", "bisl_az_MaP", "bisl_t_lat_mean", "bisl_t_MaP"]:
        if m == "lsq":
            la, lo = L.lsq_lat, L.lsq_lon
        else:
            b = m.split("_lat")[0] if "lat_mean" in m else m[:-4]
            la, lo = (L[f"{b}_lat_mean"], L[f"{b}_lon_mean"]) if "lat_mean" in m else (L[f"{b}_lat_MaP"], L[f"{b}_lon_MaP"])
        x, y = km_xy(la, lo); dx, dy = x - tx, y - ty; err = np.hypot(dx, dy)
        L[f"err_{m}"] = err
        for g, ix in L.groupby("grp").groups.items():
            e, ex, ey = pd.Series(err, index=L.index)[ix], pd.Series(dx, index=L.index)[ix], pd.Series(dy, index=L.index)[ix]
            print(f"{m:18s} {g:10s} n {e.notna().sum():3d}  median err {np.nanmedian(e):5.1f} km  "
                  f"bias E {np.nanmedian(ex):+5.1f} N {np.nanmedian(ey):+5.1f} km  share W of truth {np.nanmean(ex < 0):.2f}")
    for b in ["bisl_az", "bisl_t"]:
        x, y = km_xy(L[f"{b}_lat_mean"], L[f"{b}_lon_mean"]); dx, dy = tx - x, ty - y
        sx, sy, c = L[f"{b}_EW_stdev"], L[f"{b}_NS_stdev"], L[f"{b}_covar"].clip(-0.99, 0.99)
        m2 = (dx ** 2 / sx ** 2 - 2 * c * dx * dy / (sx * sy) + dy ** 2 / sy ** 2) / (1 - c ** 2)
        L[f"in90_{b}"] = m2 <= CHI2_90
        L[f"area90_{b}"] = np.pi * CHI2_90 * sx * sy * np.sqrt(1 - c ** 2)
        for g, d in L.groupby("grp"):
            print(f"{b:8s} {g:10s} truth inside 90% ellipse {d[f'in90_{b}'].mean():.2f} (n {d[f'in90_{b}'].notna().sum()}), "
                  f"median ellipse area {d[f'area90_{b}'].median():.0f} km2, median sd E {d[f'{b}_EW_stdev'].median():.1f} N {d[f'{b}_NS_stdev'].median():.1f} km")
    L["ns"] = L.n_sites.clip(upper=4)
    print(L.groupby(["grp", "ns"])[["err_lsq", "err_bisl_t_MaP", "in90_bisl_t"]].median().round(2).to_string())
    print(L[L.kind == "ref"].groupby("cls")[["err_lsq", "err_bisl_t_MaP", "in90_bisl_t"]].agg(["median", "size"]).round(2).to_string())
    L.drop(columns=["picks"]).to_csv(f"{O}/report.csv", index=False)
    print("REPORT_DONE")


if __name__ == "__main__":
    {"dets": dets, "locate": locate, "report": report}[sys.argv[1]]()
