"""Array (Fisher F-statistic) infrasound detection with infrapy (4 Dec 2026). The peak rule (infrasound.py) uses one sensor
per site and calls a site 'heard' when its 1-10 Hz envelope peaks >= 6 dB in the expected window; wind noise passes it
too. The CC sites are small arrays (mostly 3 sensors, tens of metres apart): a real sound wave is coherent across the
sensors and arrives from the source direction at ~340 m/s, wind noise is not coherent.

  fetch   (surface env) every sensor of one channel type per site (BDF, else HDF, else CDF; all location codes active
          at t) within INFRA_KM, t0 - 120 .. t0 + 420 s, for
            refs   the Rainier references with infrasound (infrasound.py features.csv: rock/ice falls, avalanches,
                   debris flows, icequakes, summit LF), seismic peak from infrasound.seismic_peak
            scan   N_SCAN random su of the infra scan (direct/events.parquet), seismic peak from direct/arrivals
          -> fstat/wave/<id>.npz (per site: data matrix, fs, element lat/lon), fstat/events.csv (id, kind, cls, lat,
             lon, t0, s_t)
  beam    (infrapy env) infrapy.detection.beam.run_fk, Bartlett, band BAND, WIN_S windows every STEP_S s, back azimuth
          -180..180 (4 deg), trace velocity 300..500 m/s, at most MAX_EL sensors per site; per site the threshold
          calc_det_thresh(P_VAL) from the noise windows (t0 - 115 .. t0 - 20 s), then infrapy run_fd (>= MIN_SEQ windows
          in a row above it, back-azimuth spread < BAZ_LIM). A site detects the event when a detection peaks inside the
          expected acoustic window (seismic peak + d / C_AIR, +- RULE_S) with back azimuth within BAZ_TOL of the
          site-to-source direction and trace velocity 280-450 m/s. Shifted windows (Q_SHIFTS) give false alarms.
          -> fstat/sites.parquet
  test    (surface env) per event fire = >= k sites detect (k = 1, 2, 3; >= 3 sites present), vs the peak rule on the
          same events: fire rates of rock/ice falls (sound sources), quakes (silent), scan su at shift 0 and shifted
          -> fstat/result.json
  ~/miniconda3/envs/surface/bin/python src/subtype/infra_fstat.py fetch|test
  ~/miniconda3/envs/infrapy/bin/python src/subtype/infra_fstat.py beam
"""
import os, sys, io, json, argparse, warnings
import numpy as np, pandas as pd

D = "/data/wsd01/ak287/subtype/infra_scan"
O = os.environ.get("FSTAT_OUT", os.path.join(D, "fstat"))     # FSTAT_OUT + FSTAT_EVENTS: run fetch/beam on another event list
INFRA_KM, C_AIR, RULE_S, RULE_N = 30.0, 0.34, 10.0, 3
BAND, WIN_S, SUB_S, STEP_S = (1.0, 10.0), 5.0, 2.5, 1.0
P_VAL, BAZ_TOL, MIN_SEQ, BAZ_LIM, MAX_EL = 0.01, 30.0, 3, 15.0, 6   # infrapy default p 0.01; run_fd min_seq / back_az_lim
Q_SHIFTS = [100.0, 140.0, 180.0]
PRE, POST, N_SCAN, SEED = 120, 420, 1500, 0
HERE = os.path.dirname(os.path.abspath(__file__))


# ---------------------------------------------------------------- fetch (surface env)
def _events():
    sys.path.insert(0, HERE)
    import infrasound as I
    X = pd.read_csv(os.path.join(I.D, "features.csv"))
    V = I.events().set_index("id")
    R = []
    for r in X.itertuples():
        if r.id in V.index and np.isfinite(V.loc[r.id, "lat"]):
            _, s_t = I.seismic_peak(r.id)
            if np.isfinite(s_t):
                R.append(dict(id=r.id, kind="ref", cls=r.cls, lat=V.loc[r.id, "lat"], lon=V.loc[r.id, "lon"], t0=V.loc[r.id, "t"], s_t=s_t))
    E = pd.read_parquet(os.path.join(D, "direct", "events.parquet"), columns=["id", "lat", "lon", "t_onset"]).sample(N_SCAN, random_state=SEED)
    A = pd.read_parquet(os.path.join(D, "direct", "arrivals.parquet"), columns=["id", "s_t"]).drop_duplicates("id").set_index("id").s_t
    for r in E.itertuples():
        if r.id in A.index:
            R.append(dict(id=r.id, kind="scan", cls="su", lat=r.lat, lon=r.lon, t0=pd.Timestamp(r.t_onset), s_t=A[r.id]))
    return pd.DataFrame(R)


def _fetch_one(a):
    import obspy
    sys.path.insert(0, HERE)
    import infrasound as I
    r, S = a
    p = os.path.join(O, "wave", f"{r['id']}.npz")
    if os.path.exists(p):
        return "skip"
    t = pd.Timestamp(r["t0"]); t0, t1 = t - pd.Timedelta(seconds=PRE), t + pd.Timedelta(seconds=POST)
    s = S[(S.start <= t) & (S.end > t)].copy(); s["d"] = I.F.km(s.lat, s.lon, r["lat"], r["lon"]); s = s[s.d <= INFRA_KM]
    s["rank"] = s.cha.map({"BDF": 0, "HDF": 1, "CDF": 2})
    out = {}
    for sta, g in s.groupby("sta"):
        g = g[g["rank"] == g["rank"].min()].drop_duplicates("loc")
        X, LL, fs = [], [], None
        for e in g.itertuples():
            buf = I.get(e.net, e.sta, e.loc, e.cha, t0, t1)
            if not buf:
                continue
            tr = obspy.read(io.BytesIO(buf)).merge(fill_value=0)[0]
            if fs is None:
                fs = tr.stats.sampling_rate
            if tr.stats.sampling_rate != fs or tr.stats.npts < 0.9 * (PRE + POST) * fs:
                continue
            off = int(round((pd.Timestamp(tr.stats.starttime.datetime, tz="UTC") - t0).total_seconds() * fs))
            x = np.zeros(int((PRE + POST) * fs), np.float32); y = tr.data.astype(np.float32)[max(-off, 0):]
            x[max(off, 0):max(off, 0) + len(y)] = y[:len(x) - max(off, 0)]
            X.append(x); LL.append((e.lat, e.lon))
        if len(X) >= 3:
            out[sta] = dict(x=np.array(X), fs=fs, ll=np.array(LL), d=float(g.d.iloc[0]), lat=float(g.lat.mean()), lon=float(g.lon.mean()))
    np.savez_compressed(p + ".tmp.npz", sites=np.array(out, dtype=object), allow_pickle=True)
    os.replace(p + ".tmp.npz", p)
    return len(out)


def fetch():
    from concurrent.futures import ThreadPoolExecutor
    sys.path.insert(0, HERE)
    import infrasound as I
    os.makedirs(os.path.join(O, "wave"), exist_ok=True)
    E = pd.read_csv(os.environ["FSTAT_EVENTS"]) if os.environ.get("FSTAT_EVENTS") else _events()
    E.to_csv(os.path.join(O, "events.csv"), index=False)
    print(E.groupby(["kind", "cls"]).size().to_string(), flush=True)
    S = pd.read_csv(os.path.join(I.D, "stations.csv"), dtype={"loc": str}, keep_default_na=False)
    S["start"] = pd.to_datetime(S.start, utc=True); S["end"] = pd.to_datetime(S.end, utc=True)
    with ThreadPoolExecutor(6) as ex:
        for i, n in enumerate(ex.map(_fetch_one, [(r, S) for r in E.to_dict("records")])):
            if i % 50 == 0:
                print(f"fetched {i + 1}/{len(E)}: {n}", flush=True)
    print("FETCH_DONE", flush=True)


# ---------------------------------------------------------------- beam (infrapy env)
def _baz(lat1, lon1, lat2, lon2):
    """azimuth from point 1 (site) to point 2 (source), degrees -180..180."""
    p1, p2, dl = np.radians(lat1), np.radians(lat2), np.radians(lon2 - lon1)
    return np.degrees(np.arctan2(np.sin(dl) * np.cos(p2), np.cos(p1) * np.sin(p2) - np.sin(p1) * np.cos(p2) * np.cos(dl)))


def _beam_one(r):
    import obspy
    from infrapy.detection import beam
    warnings.filterwarnings("ignore")
    p = os.path.join(O, "wave", f"{r['id']}.npz")
    if not os.path.exists(p):
        return []
    sites = np.load(p, allow_pickle=True)["sites"].item(); out = []
    baz_vals, vel_vals = np.arange(-180.0, 180.0, 4.0), np.array([300.0, 320, 340, 360, 380, 400, 450, 500])
    for sta, s in sites.items():
        st = obspy.Stream()
        for k, x in enumerate(s["x"][:MAX_EL]):
            tr = obspy.Trace(x.astype(np.float64), header=dict(network="CC", station=sta, location=f"{k:02d}", channel="BDF",
                                                              sampling_rate=s["fs"], starttime=obspy.UTCDateTime(0)))
            st.append(tr)
        ll = [list(v) for v in s["ll"][:MAX_EL]]; n_el = len(ll)
        st.detrend("demean").filter("bandpass", freqmin=BAND[0], freqmax=min(BAND[1], 0.45 * s["fs"]), corners=4, zerophase=True)
        try:
            times, peaks = beam.run_fk(st, ll, BAND, WIN_S, SUB_S, STEP_S, "bartlett", baz_vals, vel_vals,
                                       None, 1, 1, verbose=False)
        except Exception:
            continue
        tc = (times - np.datetime64("1970-01-01T00:00:00")).astype("timedelta64[ms]").astype(float) / 1000 - PRE
        baz, vel, fst = peaks[:, 0], peaks[:, 1], peaks[:, 2]
        noise = fst[(tc >= -115) & (tc < -20)]
        if len(noise) < 20:
            continue
        TB = WIN_S * (BAND[1] - BAND[0])
        thr = beam.calc_det_thresh(noise, P_VAL, TB, n_el)
        dets = beam.run_fd(times, peaks, 3600.0, TB, n_el, det_p_val=P_VAL, min_seq=MIN_SEQ, back_az_lim=BAZ_LIM, fixed_thresh=thr)
        true_baz = _baz(s["lat"], s["lon"], r["lat"], r["lon"])
        D_ = [((d_[0] - np.datetime64("1970-01-01T00:00:00")).astype("timedelta64[ms]").astype(float) / 1000 - PRE, d_[3], d_[4], d_[5]) for d_ in dets]
        exp = r["s_t"] + s["d"] / C_AIR
        row = dict(id=r["id"], sta=sta, d=s["d"], n_el=n_el, thr=float(thr), true_baz=float(true_baz), n_dets=len(D_))
        for sh in [0.0] + Q_SHIFTS:
            hit = [(t_, b_, v_, f_) for t_, b_, v_, f_ in D_ if abs(t_ - exp - sh) <= RULE_S]
            good = [h for h in hit if abs((h[1] - true_baz + 180) % 360 - 180) <= BAZ_TOL and 280 <= h[2] <= 450]
            row[f"any_{sh:.0f}"] = bool(hit); row[f"det_{sh:.0f}"] = bool(good)
            if sh == 0 and hit:
                h = max(hit, key=lambda z_: z_[3]); row.update(fstat=float(h[3]), baz_det=float(h[1]), vel_det=float(h[2]),
                                                           dbaz_det=float(abs((h[1] - true_baz + 180) % 360 - 180)))
        out.append(row)
    return out


def _beam_cached(r):
    """_beam_one with a per-event json cache, so a rerun resumes (the 3 Dec pool lost a result and hung)."""
    p = os.path.join(O, "rows", f"{r['id']}.json")
    if not os.path.exists(p):
        out = _beam_one(r)
        json.dump(out, open(p + ".tmp", "w"), default=float); os.replace(p + ".tmp", p)
    return r["id"]


def run_beam():
    from multiprocessing import Pool, TimeoutError as TO
    os.makedirs(os.path.join(O, "rows"), exist_ok=True)
    E = pd.read_csv(os.path.join(O, "events.csv"))
    with Pool(24, maxtasksperchild=20) as pool:
        jobs = [pool.apply_async(_beam_cached, (r,)) for r in E.to_dict("records")]
        for i, j in enumerate(jobs):
            try:
                j.get(timeout=1800)
            except TO:
                print("timeout", E.id.iloc[i], flush=True)
            if i % 100 == 0:
                print(f"beam {i}/{len(jobs)}", flush=True)
    rows = []
    for i in E.id:
        p = os.path.join(O, "rows", f"{i}.json")
        if os.path.exists(p):
            rows += json.load(open(p))
    pd.DataFrame(rows).to_parquet(os.path.join(O, "sites.parquet"), index=False)
    print(len(rows), "site rows; BEAM_DONE", flush=True)


# ---------------------------------------------------------------- test (surface env)
def test():
    E = pd.read_csv(os.path.join(O, "events.csv")); S = pd.read_parquet(os.path.join(O, "sites.parquet"))
    A = pd.read_parquet(os.path.join(D, "direct", "arrivals.parquet"))
    sys.path.insert(0, HERE)
    import qs_check as QC
    R = QC.ref_arrivals()[0]
    peak = pd.concat([A[A.id.isin(E.id)], R[R.id.isin(E.id)].drop(columns="cls")])
    g = S.groupby("id")
    fk = {k: {sh: (g[f"det_{sh:.0f}"].sum() >= k) & (g.size() >= 3) for sh in [0.0] + Q_SHIFTS} for k in (1, 2, 3)}
    pf = {sh: QC.fires(peak, sh) for sh in [0.0] + Q_SHIFTS}
    res = {}
    groups = [("rock/ice fall", ["rockfall", "ice fall"]), ("snow avalanche + debris flow", ["snow avalanche", "debris flow"]),
              ("icequake", ["icequake"]), ("summit LF", ["summit LF"]), ("scan su", ["su"])]
    for name, cl in groups:
        ids = E.id[E.cls.isin(cl) & E.id.isin(S.id)]
        if not len(ids):
            continue
        r = dict(n=int(len(ids)))
        both = lambda a, b, op: {sh: op(a[sh].reindex(ids).fillna(False), b[sh].reindex(ids).fillna(False)) for sh in a}
        for tag, fr in [("fstat_k1", fk[1]), ("fstat_k2", fk[2]), ("fstat_k3", fk[3]), ("peak_k3", pf),
                        ("peak_k3_or_fstat_k2", both(pf, fk[2], lambda a, b: a | b)), ("peak_k3_and_fstat_k1", both(pf, fk[1], lambda a, b: a & b))]:
            f0 = fr[0.0].reindex(ids).fillna(False).mean(); fq = np.mean([fr[s].reindex(ids).fillna(False).mean() for s in Q_SHIFTS])
            r[tag] = dict(fire=round(float(f0), 3), shifted=round(float(fq), 4))
        res[name] = r
        print(name, r, flush=True)
    S0 = S[S.any_0]
    res["site_level"] = dict(n_sites=len(S), det_share=round(float(S.det_0.mean()), 3), det_share_shifted=round(float(np.mean([S[f"det_{s:.0f}"].mean() for s in Q_SHIFTS])), 4),
                             any_share=round(float(S.any_0.mean()), 3), any_share_shifted=round(float(np.mean([S[f"any_{s:.0f}"].mean() for s in Q_SHIFTS])), 4),
                             median_dbaz_timed=round(float(S0.dbaz_det.median()), 1) if len(S0) else None)
    print(res["site_level"])
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1)
    print("TEST_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["fetch", "beam", "test"]); a = ap.parse_args()
    dict(fetch=fetch, beam=run_beam, test=test)[a.step]()
