"""PhD forward model, test 1 (5 Dec 2026): does a source moving down the glacier explain the Nisqually 2011 envelopes?

station_terms.py: after station correction, point sources at the summit keep nearly the same duration from 1 to 20 km
(-0.12 s/km), but the ten ESEC 'Nisqually 1-10' rock-ice avalanches (June-July 2011) are much longer at the nearest
station than far away (-5.4 s/km). A source that moves along a long path changes its distance to each station during
the event; a near station sees that change strongly, a far one hardly. Test: fit two envelope models per event.
  static   the source sits at the ESEC location, radiates a time function a(t) for T s
  moving   the same, but the source slides down the steepest-descent path on the DEM at speed v for a runout L
Envelope at station j (1-20 Hz, amplitude): E_j(t) = sum_tau a(tau) G(r_j(tau)) h(t - tau - r_j(tau)/BETA), with
G(r) = r^-N 10^(-K r) (path_site: N = 0.5, K of 4-8 Hz per km), r_j the slant distance (DEM elevation of the source,
station elevation from the DEM), h a scattering coda exp(-t/tc) smoothed by the 2-s RMS window; a(tau) flat, or
decaying linearly to 0 (both tried, as is tc).
Fit: per station shape only (each envelope scaled to its peak), misfit = mean over stations of the mean squared
difference of log10 envelopes clipped at 10^-1.5 of the peak, over -20..+200 s, with one time shift per event (grid).
Grid: static T in 10..150 s; moving v in 5..60 m/s, L in 0.5..6 km. Comparison per event: best misfit, and the slope
of the predicted vs observed duration (1/4 of peak) against distance.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/moving_source.py
Out: W/moving_source/{fits.csv, stations.csv, path.csv, result.json}
"""
import os, sys, json, math, itertools, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.signal as ss
from scipy.ndimage import gaussian_filter
from scipy.stats import theilslopes

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
W = P.W; O = os.path.join(W, "moving_source"); WM = os.path.join(W, "full_net", "wave_multi")
DEM, Z, X0, Y0 = "/data/wsd01/ak287/validate/dem_z11_329_333_719_723.npy", 11, 329, 719
N_SP, BETA, DT = 0.5, 2.0, 0.5
K = json.load(open(os.path.join(W, "model2.json")))["model"]["4-8"]["K"]
T_GRID = [10, 15, 20, 30, 40, 50, 60, 80, 100, 120, 150]
V_GRID = [5, 7.5, 10, 15, 20, 30, 40, 60]
L_GRID = [0.5, 1, 1.5, 2, 3, 4, 6]
TC_GRID = [2, 5, 10, 20]
SHIFTS = np.arange(-20, 21, 2.0)
CLIP = -1.5


# ---------------------------------------------------------------- DEM and path
def _pix(lat, lon):
    n = 2 ** Z
    x = ((lon + 180) / 360 * n - X0) * 256
    y = ((1 - math.log(math.tan(math.radians(lat)) + 1 / math.cos(math.radians(lat))) / math.pi) / 2 * n - Y0) * 256
    return y, x


def _ll(y, x):
    n = 2 ** Z
    lon = (x / 256 + X0) / n * 360 - 180
    lat = math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * (y / 256 + Y0) / n))))
    return lat, lon


def dem():
    return np.load(DEM).astype(float)


def elev(H, lat, lon):
    y, x = _pix(lat, lon); iy, ix = int(round(y)), int(round(x))
    return float(H[iy, ix]) if 0 <= iy < H.shape[0] and 0 <= ix < H.shape[1] else np.nan   # outside the DEM tile


def descent(H, lat, lon, step=0.5, max_km=8.0):
    """Steepest-descent path on the smoothed DEM (pixel units), every ~20 m, until it flattens or runs max_km."""
    Hs = gaussian_filter(H, 2.0); gy, gx = np.gradient(Hs)
    y, x = _pix(lat, lon); pts = [(y, x)]; km_px = 156543.03 * math.cos(math.radians(46.85)) / 2 ** Z / 256 * 256 / 1000 / 256 * 256
    px_m = 156543.03 * math.cos(math.radians(46.85)) / 2 ** Z   # metres per pixel
    s = 0.0
    while s < max_km * 1000:
        iy, ix = int(round(y)), int(round(x))
        g = np.array([gy[iy, ix], gx[iy, ix]]); ng = np.hypot(*g)
        if ng * 1.0 / px_m < np.tan(np.radians(4)):
            break
        y, x = y - step * g[0] / ng, x - step * g[1] / ng; s += step * px_m; pts.append((y, x))
    P_ = pd.DataFrame([(*_ll(y, x), float(Hs[int(round(y)), int(round(x))])) for y, x in pts], columns=["lat", "lon", "elev"])
    seg = np.hypot(np.diff(P_.lat) * 110.57, np.diff(P_.lon) * 111.32 * math.cos(math.radians(46.85)))
    P_["s_km"] = np.r_[0, np.cumsum(seg)]
    return P_


# ---------------------------------------------------------------- observed envelopes
def observed(eid, t0):
    warnings.filterwarnings("ignore")
    z = np.load(os.path.join(WM, f"{eid}.npz"), allow_pickle=True); t_start = pd.Timestamp(str(z["start"]))
    off = (pd.Timestamp(t0) - t_start).total_seconds(); out = []
    for i in range(len(z["data"])):
        x = np.asarray(z["data"][i], float); fs = float(z["fs"][i]); ns, cha = str(z["stations"][i]), str(z["channel"][i])
        if len(x) < (off + 120) * fs or np.allclose(x, 0) or fs < 40:
            continue
        v = P.to_velocity(ss.detrend(x * ss.windows.tukey(len(x), 0.02)), fs, ns, cha, t_start + pd.Timedelta(off, "s"))
        if v is None:
            continue
        y = ss.sosfiltfilt(ss.butter(4, [1, 20], "bandpass", fs=fs, output="sos"), v)
        n = int(2 * fs); k = int(DT * fs); c = np.cumsum(np.r_[0, y ** 2]); j = np.arange(0, len(y) - n, k)
        e = np.sqrt((c[j + n] - c[j]) / n); t = j / fs + 1.0 - off
        nz = np.median(e[(t >= -115) & (t < -30)]); m = (t >= -20) & (t <= 200)
        if not nz > 0 or 20 * np.log10(e[m].max() / nz) < 15:
            continue
        out.append(dict(sta=ns, cha=cha, lat=float(z["lat"][i]), lon=float(z["lon"][i]), t=t[m], e=e[m], nz=float(nz)))
    return out


# ---------------------------------------------------------------- model
def model_env(r_tau, amp_tau, tc, t_out):
    """r_tau: (n_sta, n_tau) slant km; amp_tau: (n_tau,) source amplitude; returns (n_sta, len(t_out)) envelopes (energy sum)."""
    tau = np.arange(r_tau.shape[1]) * DT
    G = r_tau ** -N_SP * 10 ** (-K * r_tau)
    arr = tau[None, :] + r_tau / BETA
    E = np.zeros((r_tau.shape[0], len(t_out)))
    idx = np.clip(np.round((arr - t_out[0]) / DT).astype(int), 0, len(t_out) - 1)
    w = (amp_tau[None, :] * G) ** 2
    for j in range(r_tau.shape[0]):
        np.add.at(E[j], idx[j], w[j])
    kern = np.exp(-np.arange(0, 6 * tc, DT) / tc); box = np.ones(int(2 / DT))
    E = np.array([np.convolve(np.convolve(e, kern)[:len(t_out)], box / len(box), "same") for e in E])
    return np.sqrt(E)


def misfit(obs, mod, t_out):
    tot = []
    for o, m in zip(obs, mod):
        mo = np.interp(o["t"], t_out, m)
        lo = np.log10(np.maximum(o["e"] / o["e"].max(), 10 ** CLIP)); lm = np.log10(np.maximum(mo / (mo.max() or 1), 10 ** CLIP))
        keep = (lo > CLIP) | (lm > CLIP)
        tot.append(np.mean((lo[keep] - lm[keep]) ** 2) if keep.any() else 0.0)
    return float(np.mean(tot))


def dur(t, e):
    return float(np.sum(e >= 0.25 * e.max()) * (t[1] - t[0]))


def fit_event(args):
    eid, t0, lat, lon = args
    H = dem(); path = descent(H, lat, lon)
    obs = observed(eid, t0)
    if len(obs) < 4:
        return None
    sel = [(o["lat"], o["lon"], elev(H, o["lat"], o["lon"])) for o in obs]
    t_out = np.arange(-60, 260, DT)
    def slant(plat, plon, pel):
        return np.array([[max(np.sqrt(((plat - a) * 110.57) ** 2 + ((plon - b) * 111.32 * math.cos(math.radians(46.85))) ** 2 + ((pel - c) / 1000) ** 2), 0.3)
                          for plat, plon, pel in zip(np.atleast_1d(plat), np.atleast_1d(plon), np.atleast_1d(pel))] for a, b, c in sel])
    best = {}
    for kind in ("static", "moving"):
        grid = [(T, None, None) for T in T_GRID] if kind == "static" else [(None, v, L) for v in V_GRID for L in L_GRID if L <= path.s_km.max() + 1e-6]
        for (T, v, L), tc, shape in itertools.product(grid, TC_GRID, ("flat", "decay")):
            if kind == "static":
                n = int(T / DT); r = slant([path.lat[0]], [path.lon[0]], [path.elev[0]]).repeat(n, 1)
            else:
                n = max(int(L / (v / 1000) / DT), 2); s = np.arange(n) * DT * v / 1000
                r = slant(np.interp(s, path.s_km, path.lat), np.interp(s, path.s_km, path.lon), np.interp(s, path.s_km, path.elev))
            amp = np.ones(n) if shape == "flat" else np.linspace(1, 0.05, n)
            for sh in SHIFTS:
                mod = model_env(r, amp, tc, t_out - sh)
                mf = misfit(obs, mod, t_out)
                if kind not in best or mf < best[kind]["misfit"]:
                    best[kind] = dict(misfit=mf, T=T, v=v, L=L, tc=tc, shape=shape, shift=float(sh), mod=mod)
    rows = []; out = dict(id=eid, n_sta=len(obs))
    d0 = np.array([s_[0] for s_ in slant([path.lat[0]], [path.lon[0]], [path.elev[0]])])
    for kind, b in best.items():
        out.update({f"{kind}_{k}": b[k] for k in ("misfit", "T", "v", "L", "tc", "shape", "shift")})
        dm = [dur(t_out, m) for m in b["mod"]]
        out[f"{kind}_dur_slope"] = float(theilslopes(dm, d0)[0])
        for o, m_, dd, dmi in zip(obs, b["mod"], d0, dm):
            rows.append(dict(id=eid, kind=kind, sta=o["sta"], d_km=float(dd), dur_obs=dur(o["t"], o["e"]), dur_mod=dmi))
    do = [dur(o["t"], o["e"]) for o in obs]; out["obs_dur_slope"] = float(theilslopes(do, d0)[0])
    return out, rows, path.assign(id=eid)


def main():
    os.makedirs(O, exist_ok=True)
    R = pd.read_csv(os.path.join(W, "propagation", "events.csv")); R = R[R.group == "Nisqually 2011"]
    with Pool(10) as p:
        res = [x for x in p.map(fit_event, [(r.id, r.t0, r.lat, r.lon) for r in R.itertuples()]) if x is not None]
    F = pd.DataFrame([r[0] for r in res]); F.to_csv(os.path.join(O, "fits.csv"), index=False)
    pd.DataFrame([x for r in res for x in r[1]]).to_csv(os.path.join(O, "stations.csv"), index=False)
    pd.concat([r[2] for r in res]).to_csv(os.path.join(O, "path.csv"), index=False)
    cols = ["id", "n_sta", "static_misfit", "moving_misfit", "static_T", "moving_v", "moving_L", "static_tc", "moving_tc", "obs_dur_slope", "static_dur_slope", "moving_dur_slope"]
    print(F[cols].round(3).to_string(), flush=True)
    s = dict(n=len(F), moving_better=int((F.moving_misfit < F.static_misfit).sum()),
             misfit_ratio_median=round(float((F.moving_misfit / F.static_misfit).median()), 3),
             obs_dur_slope_median=round(float(F.obs_dur_slope.median()), 2), static_dur_slope_median=round(float(F.static_dur_slope.median()), 2),
             moving_dur_slope_median=round(float(F.moving_dur_slope.median()), 2),
             moving_v_median=float(F.moving_v.median()), moving_L_median=float(F.moving_L.median()))
    print(s, flush=True); json.dump(s, open(os.path.join(O, "result.json"), "w"), indent=1)
    print("MS_DONE", flush=True)


if __name__ == "__main__":
    main()
