"""The loudest acoustic su: located with infrasound and shown in a gallery (10 Dec 2026).

Events: every su of the infrasound scan (direct/events.parquet: 14 Jul 2020 - 2025, located, <= 10 km from the summit,
M >= 0) whose 1-10 Hz envelope peaks >= 6 dB within 10 s of the expected acoustic time on >= N_MIN arrays (n_coh).

  events   -> O/events.csv (id, kind, cls, lat, lon, t0 = scan onset, s_t = seismic peak after t0, M, n_coh, ...)
  fetch    every sensor of each array (infra_fstat fetch -> O/wave/<id>.npz), the seismic network
           (feasibility.fetch_one -> W/full_net/wave_multi/<id>.npz) and 3-component stations (fetch3c)
  locate   per array: Bartlett beamforming (2-10 Hz, 5 s windows every 1 s, back azimuth 0-358 deg every 2 deg, trace
           velocity 0.28-0.44 km/s); windows inside the acoustic window (seismic peak + d / 0.34 km/s - 15 ... + tail s,
           tail = 45 s unless events.csv has a 'tail' column) with
           semblance above the array's noise 95th percentile, power >= 2x noise and trace velocity 0.30-0.42 km/s.
           An array is usable with >= MIN_WIN such windows and azimuth spread <= MAX_SPREAD deg. PR03 is never used: it
           pointed NW (~315 deg) for three reference events whose true direction was ~100 deg.
           Joint grid fit (lat, lon on the 10 m DEM surface, origin time free, 0.34 km/s): back azimuths (5 deg error)
           + envelope peak times of the arrays that heard it (3 s error); the worst array is dropped while its azimuth
           residual > 30 deg (>= 3 arrays kept). 90% region: chi2 <= min + 4.61.
           -> O/locs.csv, O/alt_locs.json (gallery format), O/infra/<id>.npz (first sensor per array, gallery format)
  ~/miniconda3/envs/surface/bin/python src/subtype/loud_infra.py events|fetch|locate
"""
import os, sys, json, warnings
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [HERE, os.path.join(HERE, "..", "source")]
D = "/data/wsd01/ak287/subtype/infra_scan"; O = os.path.join(D, "loud8")
W = "/data/wsd01/ak287/source/epoch"
N_MIN, C_AIR, PRE = 8, 0.34, 120.0
F1, F2, WIN, STEP = 2.0, 10.0, 5.0, 1.0
BAZ = np.arange(0, 360, 2.0); VEL = np.arange(0.28, 0.45, 0.02)
MIN_WIN, MAX_SPREAD, SIG_B, SIG_T, DROP_DEG = 4, 15.0, 5.0, 3.0, 30.0
NEVER = {"PR03"}
SUM = (46.8528, -121.7604); KX = 111.2 * np.cos(np.radians(SUM[0]))


def events():
    E = pd.read_parquet(os.path.join(D, "direct", "events.parquet"))
    A = pd.read_parquet(os.path.join(D, "direct", "arrivals.parquet"))
    st = A.drop_duplicates("id").set_index("id").s_t
    E = E[E.n_coh >= N_MIN].copy()
    E = E.assign(kind="scan", cls="su", t0=pd.to_datetime(E.t_onset, utc=True), s_t=E.id.map(st))
    os.makedirs(O, exist_ok=True)
    E[["id", "kind", "cls", "lat", "lon", "t0", "s_t", "M", "n_coh", "n_infra", "coh_stations", "loc_basis", "d_summit_km",
       "surf_elev_km", "sector", "s_db"]].to_csv(os.path.join(O, "events.csv"), index=False)
    print(len(E), "events with n_coh >=", N_MIN, E.groupby(pd.to_datetime(E.t_onset).dt.year).size().to_dict())


def _seis(a):
    import feasibility as FZ, fetch3c as F3
    warnings.filterwarnings("ignore")
    r, S = a
    out = []
    for f in (lambda: FZ.fetch_one(r, S, "wave_multi"), lambda: F3.fetch_one(r, S)):
        try:
            out.append(f())
        except Exception as ex:
            out.append("error " + repr(ex)[:80])
    return r["id"], out


def fetch():
    from multiprocessing import Pool, Semaphore
    import subprocess
    import feasibility as FZ, full_network_features as FN
    E = pd.read_csv(os.path.join(O, "events.csv"))
    env = dict(os.environ, FSTAT_OUT=O, FSTAT_EVENTS=os.path.join(O, "events.csv"))
    pa = subprocess.Popen([sys.executable, os.path.join(HERE, "infra_fstat.py"), "fetch"], env=env,
                          stdout=open(os.path.join(O, "fetch_arrays.log"), "w"), stderr=subprocess.STDOUT)
    FZ.W, FZ.MULTI_STA = os.path.join(W, "full_net"), FN.N_ALL
    S = FZ.stations()
    R = [dict(id=r.id, t0=pd.Timestamp(r.t0), t1=pd.Timestamp(r.t0), t=pd.Timestamp(r.t0), lat=r.lat, lon=r.lon, cls="su")
         for r in E.itertuples()]

    def init(sem):
        FZ.init_worker(sem); FZ.W, FZ.MULTI_STA = os.path.join(W, "full_net"), FN.N_ALL
    with Pool(6, init, (Semaphore(4),)) as pool:
        for i, (k, n) in enumerate(pool.imap_unordered(_seis, [(r, S) for r in R])):
            if i % 10 == 0 or any(str(x).startswith("error") for x in n):
                print(f"seismic {i + 1}/{len(R)} {k}: {n}", flush=True)
    pa.wait()
    print("FETCH_DONE", flush=True)


# ---------------------------------------------------------------- locate
def km(la1, lo1, la2, lo2):
    return np.hypot((la1 - la2) * 111.19, (lo1 - lo2) * 111.19 * np.cos(np.radians(46.85)))


def baz_to(lat1, lon1, lat2, lon2):
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl))) % 360


def fk(x, fs, ll, keep=None):
    """x (nel, n) -> window centres (s after t0), semblance (nt, nbaz, nvel), mean power per window; keep(t) picks windows."""
    ll = np.asarray(ll, float)
    r = np.c_[(ll[:, 1] - ll[:, 1].mean()) * 111.19 * np.cos(np.radians(ll[:, 0].mean())), (ll[:, 0] - ll[:, 0].mean()) * 111.19]
    th = np.radians(BAZ)[:, None, None]; tau = -(r[None, None, :, 0] * np.sin(th) + r[None, None, :, 1] * np.cos(th)) / VEL[None, :, None]
    n = int(WIN * fs); st = int(STEP * fs); f = np.fft.rfftfreq(n, 1 / fs); fb = (f >= F1) & (f <= F2)
    ph = np.exp(2j * np.pi * f[fb][None, None, None, :] * tau[..., None]); tap = np.hanning(n)
    T, Sm, P = [], [], []
    for i0 in range(0, x.shape[1] - n, st):
        if keep is not None and not keep(i0 / fs + WIN / 2 - PRE):
            continue
        seg = x[:, i0:i0 + n]; X = np.fft.rfft(seg * tap, axis=1)[:, fb]; den = x.shape[0] * (np.abs(X) ** 2).sum()
        T.append(i0 / fs + WIN / 2 - PRE); P.append(float(np.mean(seg ** 2)))
        Sm.append((np.abs((ph * X[None, None]).sum(2)) ** 2).sum(-1) / den / x.shape[0] if den > 0 else np.zeros(tau.shape[:2]))
    return np.array(T), np.array(Sm), np.array(P)


def array_baz(s, s_t, tail=45.0):
    from scipy.signal import butter, sosfiltfilt
    x = np.asarray(s["x"], float); fs = float(s["fs"])
    x = sosfiltfilt(butter(4, [F1, min(F2, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x - x.mean(1, keepdims=True), axis=1)
    if np.any(np.std(x, 1) == 0):
        return None
    exp = s_t + s["d"] / C_AIR
    T, Sm, P = fk(x, fs, s["ll"], keep=lambda t: -110 < t < -20 or exp - 15 < t < exp + tail); smax = Sm.reshape(len(T), -1).max(1)
    noise = (T > -110) & (T < -20); thr = np.quantile(smax[noise], 0.95); snr = P / np.median(P[noise])
    bi = [np.unravel_index(m.argmax(), m.shape) for m in Sm]; bz = BAZ[[b for b, _ in bi]]; vv = VEL[[v for _, v in bi]]
    sig = (T > exp - 15) & (T < exp + tail) & (smax > thr) & (snr > 2) & (vv >= 0.30) & (vv <= 0.42)
    if sig.sum() < MIN_WIN:
        return dict(n=int(sig.sum()))
    w = smax[sig] * np.log(snr[sig]); c = np.sum(w * np.exp(1j * np.radians(bz[sig]))) / w.sum()
    spread = float(np.degrees(np.sqrt(-2 * np.log(max(abs(c), 1e-9)))))
    return dict(n=int(sig.sum()), baz=float(np.degrees(np.angle(c)) % 360), spread=spread, sem=float(smax[sig].mean()),
                t_first=float(T[sig].min()))


_G = {}


def _init_loc():
    from scipy.interpolate import RegularGridInterpolator
    dem = np.load("/data/wsd01/ak287/locate/tune/dem.npz")
    Zc = RegularGridInterpolator((dem["lats"], dem["lons"]), dem["z"], bounds_error=False, fill_value=np.nan)
    LA, LO = np.meshgrid(np.arange(46.74, 46.97, 0.001), np.arange(-121.93, -121.59, 0.0014), indexing="ij")
    _G.update(Zc=Zc, LA=LA, LO=LO, ZS=Zc(np.c_[LA.ravel(), LO.ravel()]).reshape(LA.shape) / 1000,
              z10=np.load(os.path.join(HERE, "..", "..", "dashboard", "ref_gallery", "zoom", "dem10.npy")),
              A=pd.read_parquet(os.path.join(D, "direct", "arrivals.parquet")))


def _loc_one(r):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    warnings.filterwarnings("ignore")
    Zc, LA, LO, ZS, z10, A = (_G[k] for k in ("Zc", "LA", "LO", "ZS", "z10", "A")); ZK, PX = 8.0, z10.shape[0]
    r = pd.Series(r)
    p = os.path.join(O, "wave", f"{r.id}.npz")
    if not os.path.exists(p):
        return dict(id=r.id, ok=False, n_baz=0, n_tp=0), None
    sites = np.load(p, allow_pickle=True)["sites"].item()
    if not sites:
        return dict(id=r.id, ok=False, n_baz=0, n_tp=0), None
    k = sorted(sites, key=lambda q: sites[q]["d"])
    np.savez_compressed(os.path.join(O, "infra", f"{r.id}.npz"), data=np.array([sites[q]["x"][0] for q in k], dtype=object),
                        stations=np.array(["CC." + q for q in k]), fs=np.array([sites[q]["fs"] for q in k]),
                        dist=np.array([sites[q]["d"] for q in k]), start=str(pd.Timestamp(r.t0) - pd.Timedelta(seconds=PRE)),
                        allow_pickle=True)
    per = {}
    for sta, s in sites.items():
        b = array_baz(s, r.s_t, float(r.get("tail", 45.0)))
        if b:
            per[sta] = dict(lat=float(s["lat"]), lon=float(s["lon"]), d=float(s["d"]), **b)
    good = [q for q, v in per.items() if "baz" in v and v["n"] >= MIN_WIN and v["spread"] <= MAX_SPREAD and q not in NEVER]
    a = A[(A.id == r.id) & (A.snr >= 6) & ((A.tp - A.s_t - A.d / C_AIR).abs() <= 10)]
    tp = {q: float(t) for q, t in zip(a.sta, a.tp) if q in sites and q not in NEVER}
    RT = {q: np.sqrt(km(LA, LO, sites[q]["lat"], sites[q]["lon"]) ** 2 + (ZS - float(Zc([[sites[q]["lat"], sites[q]["lon"]]])[0]) / 1000) ** 2)
          for q in set(good) | set(tp)}

    def fit(use):
        chi = np.zeros(LA.shape)
        for q in use:
            chi += (((baz_to(per[q]["lat"], per[q]["lon"], LA, LO) - per[q]["baz"] + 180) % 360 - 180) / SIG_B) ** 2
        if len(tp) >= 3:
            res = np.stack([tp[q] - RT[q] / C_AIR for q in tp], -1); t0 = np.median(res, -1)
            chi += (((res - t0[..., None]) / SIG_T) ** 2).sum(-1)
        else:
            t0 = np.full(LA.shape, np.nan)
        return chi, t0
    dropped = []
    while True:
        chi, t0 = fit(good); j = np.unravel_index(np.nanargmin(chi), chi.shape)
        res = {q: abs((baz_to(per[q]["lat"], per[q]["lon"], LA[j], LO[j]) - per[q]["baz"] + 180) % 360 - 180) for q in good}
        if not res or len(good) <= 3:
            break
        q = max(res, key=res.get)
        if res[q] <= DROP_DEG:
            break
        good.remove(q); dropped.append(q)
    if len(good) < 2 and len(tp) < 4:
        return dict(id=r.id, ok=False, n_baz=len(good), n_tp=len(tp)), None
    la0, lo0 = float(LA[j]), float(LO[j]); reg = chi <= chi[j] + 4.61
    seg = max(plt.contour(LO, LA, chi, levels=[chi[j] + 4.61]).allsegs[0], key=len); plt.close("all")
    seg = seg[::max(1, len(seg) // 60)]
    x0, y0 = (lo0 - SUM[1]) * KX, (la0 - SUM[0]) * 111.2
    if abs(x0) < ZK and abs(y0) < ZK:
        c = (np.arange(PX) + 0.5) * 2 * ZK / PX - ZK; el = float(z10[np.abs(-c - y0).argmin(), np.abs(c - x0).argmin()])
    else:
        el = float(ZS[j] * 1000)
    res_b = {q: round(float((baz_to(per[q]["lat"], per[q]["lon"], la0, lo0) - per[q]["baz"] + 180) % 360 - 180)) for q in good}
    area = float(reg.sum() * 0.111 * 0.107)
    row = dict(id=r.id, ok=True, lat=la0, lon=lo0, elev=round(el), t0_air=float(t0[j]), s_t=r.s_t, chi2=float(chi[j]),
               n_baz=len(good), n_tp=len(tp), area_km2=round(area, 2), d_cat=float(km(la0, lo0, r.lat, r.lon)),
               d_summit=float(km(la0, lo0, *SUM)), used=",".join(good), dropped=",".join(dropped), baz_res=json.dumps(res_b))
    alt = dict(lat=round(la0, 4), lon=round(lo0, 4), elev=int(round(el, -1)), elev_src="USGS 3DEP 10 m", x=round(x0, 2), y=round(y0, 2),
               d_flow=round(float(km(la0, lo0, r.lat, r.lon)), 1),
               region=[[round(float((lo - SUM[1]) * KX), 2), round(float((la - SUM[0]) * 111.2), 2)] for lo, la in seg],
               rays=[dict(sta=q, x=round((v["lon"] - SUM[1]) * KX, 2), y=round((v["lat"] - SUM[0]) * 111.2, 2), baz=round(v["baz"]), used=q in good)
                     for q, v in per.items() if "baz" in v],
               method="infrasound back azimuths + arrival times (joint fit, automatic)",
               note=(f"Automatic joint fit: back azimuths at {', '.join(good) or 'none'}"
                     + (f" (dropped {', '.join(dropped)})" if dropped else "") + f"; envelope peak times at {len(tp)} arrays. "
                     f"Sound origin time {t0[j] - r.s_t:+.1f} s from the seismic peak. 90% region {area:.1f} km2. "
                     "Listed location = catalog seismic location."))
    return row, alt


def locate():
    from multiprocessing import Pool
    E = pd.read_csv(os.path.join(O, "events.csv")); os.makedirs(os.path.join(O, "infra"), exist_ok=True)
    rows, alt = [], {}
    with Pool(12, _init_loc) as pool:
        for row, a in pool.imap_unordered(_loc_one, E.to_dict("records")):
            rows.append(row)
            if a:
                alt[row["id"]] = a
            print(row["id"], row["ok"], f"{row.get('lat', np.nan):.4f},{row.get('lon', np.nan):.4f}", f"d_cat {row.get('d_cat', np.nan):.1f} km",
                  f"area {row.get('area_km2', np.nan):.1f}", f"baz {row['n_baz']} tp {row['n_tp']}", flush=True)
    pd.DataFrame(rows).to_csv(os.path.join(O, "locs.csv"), index=False)
    json.dump(alt, open(os.path.join(O, "alt_locs.json"), "w"))
    L = pd.DataFrame(rows); ok = L[L.ok == True]
    print(f"located {len(ok)}/{len(L)}; median area {ok.area_km2.median():.1f} km2; median distance to catalog location {ok.d_cat.median():.1f} km; "
          f"origin - seismic peak median {(ok.t0_air - ok.s_t).median():+.1f} s", "LOCATE_DONE", flush=True)


if __name__ == "__main__":
    dict(events=events, fetch=fetch, locate=locate)[sys.argv[1]]()
