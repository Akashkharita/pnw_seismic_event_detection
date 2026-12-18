"""Joint seismic + infrasound location of the heard su (loud8), 10 Dec 2026.

The infrasound-only fit (loud_infra.locate) leaves the origin time free, so with every array on the W/SW side the fix can
slide along the rays. Here the seismic envelope peaks pin the origin time: seismic and acoustic envelope peaks are taken
as emitted together (infrasound-only fits gave sound origin - seismic peak = -1.7 s median, i.e. about the seismic travel
time to the top station).

Grid (loud_infra: 10 m DEM surface, ~110 m nodes, 46.74-46.97 N, 121.59-121.93 W), unknowns x, y, origin time T and the
seismic envelope-peak speed V (VS grid). Data:
  infrasound back azimuths  arrays used by loud_infra (alt_locs.json rays, used=True), SIG_B deg
  infrasound arrival times  envelope peaks tp of the arrays that heard it (direct/arrivals.parquet rule), SIG_A s, 0.34 km/s
  seismic arrival times     1-20 Hz envelope peaks tp of the gallery record section (dashboard/loud_su/ev/<id>.json),
                            stations <= SEIS_DMAX km from the catalog location with SNR >= SEIS_SNR dB, SIG_S s
chi2 = sum of squared normalised residuals, T profiled out (weighted mean); worst time residual dropped while > 3 sigma
and worst azimuth while > 30 deg (keeping >= 3 seismic and >= 2 infrasound times). 90% region chi2 <= min + 4.61 x
max(1, chi2_min / dof).
Variants (same code, data subsets): joint (all), infra (azimuths + air times, T free: the old fit), times (seismic +
air times, no azimuths), baz (azimuths only). times and baz share no data, so their distance is a check of accuracy.
  ~/miniconda3/envs/surface/bin/python src/subtype/joint_loc.py [SIG_S]
Out: /data/wsd01/ak287/subtype/infra_scan/loud8/joint/{locs.csv, alt_locs.json}
"""
import os, sys, json, warnings
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import loud_infra as LI                                        # noqa: E402

L8 = "/data/wsd01/ak287/subtype/infra_scan/loud8"
EV = os.path.join(HERE, "..", "..", "dashboard", "loud_su", "ev")
SIG_B, SIG_A, SIG_S = 5.0, 3.0, float(sys.argv[1]) if len(sys.argv) > 1 else 2.0
SEIS_DMAX, SEIS_SNR = 15.0, 15.0
O = os.path.join(L8, "joint" if SIG_S == 2.0 else f"joint_sig{SIG_S:g}")     # robustness runs go beside the main one
VS = np.arange(1.5, 3.51, 0.25)
SUM, KX = LI.SUM, LI.KX


def data(r, A, alt, Zc):
    a = A[(A.id == r.id) & (A.snr >= 6) & ((A.tp - A.s_t - A.d / LI.C_AIR).abs() <= 10)]
    rays = {q["sta"]: q for q in alt.get("rays", []) if q["used"]}
    arr = {}
    for q in set(a.sta) | set(rays):
        if q in LI.NEVER:
            continue
        ry = rays.get(q) or next((v for v in alt.get("rays", []) if v["sta"] == q), None)
        if ry is None:                                         # array that heard it but had no beam: position from wave file
            continue
        lat, lon = SUM[0] + ry["y"] / 111.2, SUM[1] + ry["x"] / KX
        arr[q] = dict(lat=lat, lon=lon, z=float(Zc([[lat, lon]])[0]) / 1000, baz=ry["baz"] if q in rays else None,
                      tp=float(a.tp[a.sta == q].iloc[0]) if q in set(a.sta) else None)
    seis = {}
    p = os.path.join(EV, f"{r.id}.json")
    if os.path.exists(p):
        for s in json.load(open(p))["rec"]:
            if s["lat"] is None or s["tp"] is None or not np.isfinite(s["tp"]) or s["snr"] is None or s["snr"] < SEIS_SNR:
                continue
            if LI.km(s["lat"], s["lon"], r.lat, r.lon) > SEIS_DMAX:
                continue
            seis[s["sta"]] = dict(lat=s["lat"], lon=s["lon"], z=float(Zc([[s["lat"], s["lon"]]])[0]) / 1000, tp=float(s["tp"]))
    return arr, seis


def fit(arr, seis, LA, LO, ZS, use_baz=True, use_air=True, use_seis=True):
    R = {k: np.sqrt(LI.km(LA, LO, v["lat"], v["lon"]) ** 2 + (ZS - v["z"]) ** 2) for k, v in {**arr, **seis}.items()}
    bz = [k for k, v in arr.items() if use_baz and v["baz"] is not None]
    ta = [k for k, v in arr.items() if use_air and v["tp"] is not None]
    ts = [k for k in seis if use_seis]
    best = None
    for V in (VS if ts else [np.nan]):
        while True:
            chi = np.zeros(LA.shape)
            for k in bz:
                chi += (((LI.baz_to(arr[k]["lat"], arr[k]["lon"], LA, LO) - arr[k]["baz"] + 180) % 360 - 180) / SIG_B) ** 2
            obs = [(arr[k]["tp"], R[k] / LI.C_AIR, SIG_A, k) for k in ta] + [(seis[k]["tp"], R[k] / V, SIG_S, k) for k in ts]
            T = None
            if obs and (ts or len(ta) >= 2):
                w = np.array([1 / s ** 2 for _, _, s, _ in obs])
                T = sum(wi * (t - tt) for wi, (t, tt, _, _) in zip(w, obs)) / w.sum()
                for t, tt, s, _ in obs:
                    chi += ((t - tt - T) / s) ** 2
            j = np.unravel_index(np.nanargmin(chi), chi.shape)
            res_t = {k: (t - tt[j] - T[j]) / s for t, tt, s, k in obs} if T is not None else {}
            res_b = {k: ((LI.baz_to(arr[k]["lat"], arr[k]["lon"], LA[j], LO[j]) - arr[k]["baz"] + 180) % 360 - 180) for k in bz}
            ks = max(res_t, key=lambda k: abs(res_t[k]), default=None); kb = max(res_b, key=lambda k: abs(res_b[k]), default=None)
            if ks is not None and abs(res_t[ks]) > 3 and ((ks in ts and len(ts) > 3) or (ks in ta and len(ta) > 2)):
                (ts if ks in ts else ta).remove(ks); continue
            if kb is not None and abs(res_b[kb]) > 30 and len(bz) > 2:
                bz.remove(kb); continue
            break
        dof = max(1, len(bz) + len(ta) + len(ts) - 3 - (1 if ts else 0))
        if best is None or chi[j] < best["chi2"]:
            best = dict(chi2=float(chi[j]), j=j, chi=chi, V=V, T=float(T[j]) if T is not None else np.nan, dof=dof,
                        n_baz=len(bz), n_air=len(ta), n_seis=len(ts), seis=",".join(ts), res_b=res_b, res_t=res_t)
        ts = [k for k in seis if use_seis]; bz = [k for k, v in arr.items() if use_baz and v["baz"] is not None]
        ta = [k for k, v in arr.items() if use_air and v["tp"] is not None]
    return best


def main():
    warnings.filterwarnings("ignore")
    LI._init_loc(); Zc, LA, LO, ZS, A = (LI._G[k] for k in ("Zc", "LA", "LO", "ZS", "A"))
    E = pd.read_csv(f"{L8}/events.csv"); ALT = json.load(open(f"{L8}/alt_locs.json")); os.makedirs(O, exist_ok=True)
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    rows, alts = [], {}
    for r in E.itertuples():
        if r.id not in ALT:
            continue
        arr, seis = data(r, A, ALT[r.id], Zc); row = dict(id=r.id, n_arr=len(arr), n_seis_avail=len(seis))
        for name, kw in [("joint", {}), ("infra", dict(use_seis=False)), ("times", dict(use_baz=False)), ("baz", dict(use_air=False, use_seis=False))]:
            b = fit(arr, seis, LA, LO, ZS, **kw)
            if b is None or (name == "times" and b["n_seis"] == 0) or (name == "baz" and b["n_baz"] < 2):
                continue
            j = b["j"]; s = max(1.0, b["chi2"] / b["dof"]); reg = b["chi"] <= b["chi2"] + 4.61 * s
            row.update({f"{name}_lat": float(LA[j]), f"{name}_lon": float(LO[j]), f"{name}_area": float(reg.sum() * 0.111 * 0.107),
                        f"{name}_edge": bool(j[0] in (0, LA.shape[0] - 1) or j[1] in (0, LA.shape[1] - 1)), f"{name}_chi2dof": b["chi2"] / b["dof"],
                        f"{name}_V": b["V"], f"{name}_n_baz": b["n_baz"], f"{name}_n_air": b["n_air"], f"{name}_n_seis": b["n_seis"]})
            if name == "joint":
                seg = max(plt.contour(LO, LA, b["chi"], levels=[b["chi2"] + 4.61 * s]).allsegs[0], key=len); plt.close("all")
                seg = seg[::max(1, len(seg) // 60)]; x0, y0 = (LA[j] * 0 + LO[j] - SUM[1]) * KX, (LA[j] - SUM[0]) * 111.2
                el = float(ZS[j] * 1000)
                alts[r.id] = dict(lat=round(float(LA[j]), 4), lon=round(float(LO[j]), 4), elev=int(round(el, -1)), elev_src="USGS 3DEP (grid)",
                                  x=round(float(x0), 2), y=round(float(y0), 2), d_flow=round(float(LI.km(LA[j], LO[j], r.lat, r.lon)), 1),
                                  region=[[round(float((lo - SUM[1]) * KX), 2), round(float((la - SUM[0]) * 111.2), 2)] for lo, la in seg],
                                  rays=ALT[r.id]["rays"], method="joint seismic + infrasound (automatic)",
                                  note=(f"Joint fit: {b['n_baz']} array azimuths, {b['n_air']} array arrival times, {b['n_seis']} seismic "
                                        f"envelope-peak times (V {b['V']:.2f} km/s), shared origin time. 90% region "
                                        f"{reg.sum() * 0.111 * 0.107:.1f} km2. Listed location = catalog seismic location."))
        rows.append(row); print(r.id, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items() if k.endswith(("_lat", "_area", "_n_seis"))}, flush=True)
    D = pd.DataFrame(rows).set_index("id"); D = D.join(E.set_index("id")[["lat", "lon"]].rename(columns={"lat": "cat_lat", "lon": "cat_lon"}))
    D.to_csv(f"{O}/locs.csv"); json.dump(alts, open(f"{O}/alt_locs.json", "w"))
    summary(D)


def summary(D):
    km = LI.km
    ok = lambda n: D[f"{n}_lat"].notna() & ~D.get(f"{n}_edge", False).astype(bool)
    print(f"\nSIG_S {SIG_S}: events {len(D)}; located joint {ok('joint').sum()}, infra {ok('infra').sum()}, times {ok('times').sum()}, baz {ok('baz').sum()}")
    for n in ["joint", "infra", "times", "baz"]:
        m = ok(n); print(f"  {n:6s} area median {D.loc[m, f'{n}_area'].median():5.1f} km2 | chi2/dof median {D.loc[m, f'{n}_chi2dof'].median():.2f} | "
                         f"to catalog {km(D.loc[m, f'{n}_lat'], D.loc[m, f'{n}_lon'], D.loc[m, 'cat_lat'], D.loc[m, 'cat_lon']).median():.2f} km")
    for a, b in [("times", "baz"), ("joint", "infra"), ("cat", "baz"), ("cat", "times")]:
        m = (ok(a) if a != "cat" else True) & ok(b)
        d = km(D.loc[m, f"{a}_lat"], D.loc[m, f"{a}_lon"], D.loc[m, f"{b}_lat"], D.loc[m, f"{b}_lon"])
        print(f"  {a} vs {b}: n {m.sum()}, median {d.median():.2f} km, 75% {d.quantile(.75):.2f}")
    m = ok("joint"); print("  joint V median", D.loc[m, "joint_V"].median(), "| n_seis median", D.loc[m, "joint_n_seis"].median(),
                          "| n_air median", D.loc[m, "joint_n_air"].median(), "| n_baz median", D.loc[m, "joint_n_baz"].median())


if __name__ == "__main__":
    main(); print("JOINT_DONE")
