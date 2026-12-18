"""Source characterisation, step 1: a path + site model, so later features describe the source, not the station.

Per event-station and frequency band, the peak of the 2-s RMS velocity envelope (m/s) is modelled as
    log10 A_ijb = S_ib + G_jb - N log10(R_ij) - K_b R_ij + e_ijb
  S_ib   event i's source level in band b (one free term per event and band: the corrected source spectrum)
  G_jb   station j's site term in band b (frequency-dependent amplification; mean over stations pinned to 0)
  N      geometric spreading, fixed (N_SPREAD: 0.5 = surface waves, expected for surface sources), refitted free as a check
  K_b    anelastic attenuation per km; K = pi f log10(e) / (Q v)  ->  Q_b = pi f_b log10(e) / (K_b v), v = V_KMS
Station gain changes over time are removed first with the station x quarter terms of trends/station_terms.csv re-pinned
to LO2 (as src/magnitude), frequency-independent. Distances: catalog_v3 location (onset_median) to the station, with
the station elevation above the summit plane ignored (surface source near the station's height) and R >= R_MIN km.

Data: the clustering sample (cluster_v3/wave_multi, vertical, 12-min windows, up to 8 of the 16 v3 stations); fit on
located su only, rows with band SNR >= SNR_MIN dB (lower rows sit on the noise floor and fake a flat decay).
Check (the result of this step): the residual against distance, per band, must be flat after correction, also on
held-out events (fit on even, test on odd event index), and the residual scatter must drop versus distance-only.

  ~/miniconda3/envs/surface/bin/python src/source/path_site.py amps --procs 16    # band amplitudes (once, ~20 min)
  ~/miniconda3/envs/surface/bin/python src/source/path_site.py fit
First fit (30 Nov 2026): residuals flat, but K < 0 at 1-2 and 8-16 Hz (unphysical). Two causes: (1) events sit near the
summit, so each station sees a narrow distance range (RCS 1-8 km, FMW 9-15 km) and site terms trade off with the
distance terms; (2) at 8-16 Hz 40-50% of rows beyond 6 km are under SNR_MIN and were dropped, so the surviving far rows
are the loud ones and the decay looks flat. Fixes, steps coda and fit2:
  coda   site terms from local earthquake codas (the eq anchors of the sample): coda RMS in CODA_WIN s after the
         earliest station peak, where scattered energy is nearly uniform in space, so station differences are site only;
         event + station least squares (mean of the station terms 0), rows >= CODA_SNR dB over the pre-event noise
  fit2   su path terms with those site terms held fixed, and rows under SNR_MIN kept as upper limits (censored normal,
         EM: a censored row is replaced by its expected value under the current fit, below its observed amplitude)
  check  residual vs distance on held-out events whose every station is >= SNR_MIN in the band (no censoring there)
  ~/miniconda3/envs/surface/bin/python src/source/path_site.py coda --procs 16
  ~/miniconda3/envs/surface/bin/python src/source/path_site.py fit2
Coda window test (30 Nov 2026): the 20-40 s coda still falls with distance (log amp per log R -0.24 to -0.50 on the eq
anchors), so the scattered energy has not evened out yet (strong scattering on a volcano = slow diffusion). Step
codawin measures, per band and lapse window (CODA_WINS, s after the earliest station peak), the within-event slope of
log10 coda RMS (noise-subtracted: sqrt(c^2 - n^2)) against log10 distance, on eq anchors with a catalog location, rows
>= CODA_SNR dB, events with >= 4 such stations. Slope 0 = distance-free, as coda normalisation assumes.
  ~/miniconda3/envs/surface/bin/python src/source/path_site.py codawin --procs 16
Result: no window is distance-free (20-40 s: -0.22..-0.56; later windows -0.13..-0.44, wide CIs, 89 -> ~20 eq).
Step eqsite: site terms from local earthquakes' direct peaks instead. Earthquakes sit all around the volcano, so each
station sees a 3-15x distance range (su: 1.5-7.6x) and site and distance separate. The eq anchors matched to ComCat
(predicted arrival within CC_TOL s; ComCat hypocentre, R = hypocentral distance to the station incl. its elevation,
epicentre <= EQ_EPI_MAX km) are fitted as fit_band with N fixed at 1.0 (body waves) and free; checks: held-out eq
residual vs distance, site terms stable between N choices and between halves of the eq. Then the su censored fit
(fit2) is rerun with these site terms and compared with the coda site terms on the same held-out su.
  ~/miniconda3/envs/surface/bin/python src/source/path_site.py eqsite
Full response (PS_RESP, default since 30 Nov 2026) and site terms per sensor epoch (PS_EPOCH, see epoch_map):
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/path_site.py eqsite   (then fit2)
Out: /data/wsd01/ak287/source/ (band_amps.parquet, model.json, source_spectra.parquet, check.json)
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import feasibility as F                                       # noqa: E402

W = os.environ.get("PS_OUT", "/data/wsd01/ak287/source")
# PS_GAIN=0: skip the trends station x quarter terms. Those were fitted on relabel qxn amplitudes, which look like counts
# (PANH's term steps 0.85 at the 2018-09 sensor swap, the log of its sensitivity change 0.91), while band_amps are
# already m/s with the per-epoch sensitivity; applying them would remove sensor changes twice (30 Nov 2026 check).
USE_GAIN = os.environ.get("PS_GAIN", "0") == "1"   # default off since 30 Nov 2026 (outputs with gain: *_gain)
CL = "/data/wsd01/ak287/cluster_v3"
REPO = os.path.join(HERE, "..", "..")
BANDS = [(1, 2), (2, 4), (4, 8), (8, 16)]
SNR_MIN, R_MIN, N_SPREAD, V_KMS = 10.0, 1.0, 0.5, 2.0
CODA_WIN, CODA_SNR, EM_ITER = (20, 40), 6.0, 40
CC_TOL, EQ_EPI_MAX = 10.0, 40.0
CODA_WINS = [(20, 40), (40, 80), (60, 100), (80, 140), (120, 200)]
SUMMIT = F.VOLC["Rainier"]


# PS_RESP=1: remove the full instrument response (StationXML of each station in RESP_DIR, from the EarthScope station
# service) instead of dividing by the scalar sensitivity. Short-period sensors are far from flat: STAR (L-22, 2 Hz) is
# ~4x more sensitive above 4 Hz than at the 1 Hz reference, RCS/RCM/RER/FMW (L-4C) 1.3-1.6x above 2 Hz, LON (Trillium 120
# at 40 sps) 1.2-1.6x at 8-16 Hz; RCM/FMW (2018) and RER (2022) moved to flat Trillium Compacts (30 Nov 2026).
USE_RESP = os.environ.get("PS_RESP", "1") == "1"   # default on since 30 Nov 2026 (scalar outputs: source/*)
RESP_DIR = "/data/wsd01/ak287/source/resp"
_INV, _H = {}, {}


def to_velocity(x, fs, ns, cha, t):
    """Counts -> m/s by spectral division with the channel-epoch response at time t (water level 1% of the 1-20 Hz
    maximum, cosine pre-filter 0.3-0.6 Hz and 0.8-0.95 of Nyquist). None if no response covers t."""
    from obspy import read_inventory, UTCDateTime
    if ns not in _INV:
        f = os.path.join(RESP_DIR, f"resp_{ns}.xml")
        _INV[ns] = read_inventory(f) if os.path.exists(f) else None
    inv = _INV[ns]
    if inv is None:
        return None
    sel = inv.select(channel=cha, time=UTCDateTime(t))
    chans = [c for n in sel for st in n for c in st]
    if not chans:
        return None
    c = chans[0]
    n = int(2 ** np.ceil(np.log2(len(x))))
    key = (ns, cha, str(c.start_date), fs, n)
    if key not in _H:
        fr = np.fft.rfftfreq(n, 1 / fs)
        h = c.response.get_evalresp_response_for_frequencies(np.maximum(fr, 1e-3), output="VEL")
        band = (fr >= 1) & (fr <= 20)
        wl = 0.01 * np.abs(h[band]).max()
        h = np.where(np.abs(h) < wl, wl * np.exp(1j * np.angle(h)), h)
        nyq = fs / 2
        def cos_ramp(f, a, b):
            return 0.5 * (1 - np.cos(np.pi * np.clip((f - a) / (b - a), 0, 1)))
        taper = cos_ramp(fr, 0.3, 0.6) * (1 - cos_ramp(fr, 0.8 * nyq, 0.95 * nyq))
        _H[key] = taper / h
    X = np.fft.rfft(x, n)
    return np.fft.irfft(X * _H[key], n)[:len(x)]



# PS_EPOCH=1: one site term per station and sensor epoch instead of per station. Removing the full response left steps of
# up to 0.5 in log10 amplitude at sensor/digitiser changes (FMW 2018 +0.47, STAR 2014 -0.25, RER 2022 -0.22, PANH 2018
# -0.17, OBSR 2016 -0.16 at 2-4 Hz; 30 Nov 2026), which one constant per station cannot absorb. Epochs follow the channel
# actually recorded (RER EHZ ran next to the new HHZ until 2023-06, so a date cut would be wrong): the StationXML epoch of
# that channel at the event time, consecutive epochs with the same sensor description and sensitivity (within 2%) joined.
# An epoch with fewer than MIN_EQ_EPOCH eq anchors (2-4 Hz, >= SNR_MIN) is merged into the nearest epoch in time of the
# same channel (else of the station). Key: "UW.FMW@HHZ:2018-10-12"; a station with one epoch keeps its plain name.
USE_EPOCH = os.environ.get("PS_EPOCH", "1") == "1"
MIN_EQ_EPOCH = 25


def _resp_epochs(ns):
    from obspy import read_inventory
    p = os.path.join(RESP_DIR, f"resp_{ns}.xml")
    if not os.path.exists(p):
        return pd.DataFrame(columns=["cha", "start", "desc", "sens"])
    r = [(c.code, pd.Timestamp(str(c.start_date)[:19]), ((c.sensor.description or "") if c.sensor else ""), float(c.response.instrument_sensitivity.value))
         for n in read_inventory(p) for st in n for c in st if c.code[-1] == "Z"]
    return pd.DataFrame(r, columns=["cha", "start", "desc", "sens"]).drop_duplicates(["cha", "start"]).sort_values(["cha", "start"]).reset_index(drop=True)


def _chan(p):
    z = np.load(p, allow_pickle=True)
    t = pd.Timestamp(str(z["start"])) + pd.Timedelta(F.LONG_PRE, "s")
    return [(os.path.basename(p)[:-4], str(s), str(c), t) for s, c in zip(z["stations"], z["channel"])]


def chan_table(wdir, out):
    """id, station, channel and event time of every waveform in wdir (cached in out)."""
    if os.path.exists(out):
        return pd.read_parquet(out)
    with Pool(16) as pool:
        r = pool.map(_chan, [os.path.join(wdir, f) for f in sorted(os.listdir(wdir))], chunksize=200)
    T = pd.DataFrame([x for y in r for x in y], columns=["id", "station", "cha", "t"])
    T.to_parquet(out, index=False)
    return T


def _raw_epoch(T):
    """Sensor-group label ("HHZ:2018-10-12") of each row of T (station, cha, t): the response epoch in use, joined with
    the earlier epochs of the same channel that have the same sensor description and sensitivity."""
    lab = pd.Series(None, index=T.index, dtype=object)
    for ns, g in T.groupby("station"):
        R = _resp_epochs(ns)
        for cha, h in g.groupby("cha"):
            r = R[R.cha == cha].reset_index(drop=True)
            if r.empty:
                continue
            grp, first = [], 0
            for i in range(len(r)):
                if i and (r.desc[i] != r.desc[i - 1] or abs(np.log(r.sens[i] / r.sens[i - 1])) > 0.02):
                    first = i
                grp.append(f"{cha}:{r.start[first]:%Y-%m-%d}")
            tt = pd.to_datetime(h.t)
            tt = tt.dt.tz_localize(None) if tt.dt.tz is not None else tt
            i = np.searchsorted(pd.to_datetime(r.start).to_numpy(dtype="datetime64[ns]"), tt.to_numpy(dtype="datetime64[ns]"), side="right") - 1
            lab[h.index] = [grp[k] if k >= 0 else None for k in i]
    return lab


def epoch_map():
    """{station: {raw sensor-group label: site-term key}}, built once from the eq anchors (W/epochs.json)."""
    f = os.path.join(W, "epochs.json")
    if os.path.exists(f):
        return json.load(open(f))
    E = eq_rows(key=False)
    E = E[(E.band == "2-4") & (E.snr_db >= SNR_MIN)].drop_duplicates(["id", "station"])
    S = load(key=False)
    S = S[S.band == "2-4"].drop_duplicates(["id", "station"])
    out = {}
    for ns in sorted(set(S.station) | set(E.station)):
        n_eq = E[E.station == ns].raw_ep.value_counts().to_dict()
        groups = sorted(set(S[S.station == ns].raw_ep.dropna()) | set(n_eq), key=lambda g: g.split(":")[1])
        to = {g: g for g in groups}
        def size(g):
            return sum(n_eq.get(x, 0) for x in groups if to[x] == g)
        while True:
            live = sorted(set(to.values()), key=lambda g: g.split(":")[1])
            small = [g for g in live if size(g) < MIN_EQ_EPOCH]
            if len(live) == 1 or not small:
                break
            g = min(small, key=size)
            cand = [x for x in live if x != g and x.split(":")[0] == g.split(":")[0]] or [x for x in live if x != g]
            tgt = min(cand, key=lambda x: abs(pd.Timestamp(x.split(":")[1]) - pd.Timestamp(g.split(":")[1])))
            for x in to:
                if to[x] == g:
                    to[x] = tgt
        live = set(to.values())
        out[ns] = {x: (ns if len(live) == 1 else f"{ns}@{to[x]}") for x in groups}
        out[ns]["_n_eq"] = {f"{ns}@{g}" if len(live) > 1 else ns: size(g) for g in live}
        print(ns, out[ns]["_n_eq"], flush=True)
    json.dump(out, open(f, "w"), indent=1)
    return out


def epoch_keys(T, M=None):
    """Site-term key per row of T (station, raw_ep); rows of an unseen group go to the nearest-in-time key of the station."""
    M = M if M is not None else epoch_map()
    def one(ns, g):
        m = M.get(ns)
        if not m:
            return ns
        if g in m:
            return m[g]
        ks = [k for k in m if k != "_n_eq"]
        if not ks or g is None:
            return ns if not ks else m[ks[0]]
        return m[min(ks, key=lambda x: abs(pd.Timestamp(x.split(":")[1]) - pd.Timestamp(g.split(":")[1])))]
    return pd.Series([one(ns, g) for ns, g in zip(T.station, T.raw_ep)], index=T.index)


def add_epoch(A, chan):
    """Keep the plain station in 'sta'; 'station' becomes the site-term key (when USE_EPOCH)."""
    A = A.merge(chan[["id", "station", "cha", "t"]], on=["id", "station"], how="left")
    A["raw_ep"] = _raw_epoch(A)
    A["sta"] = A.station
    return A


def _one(p):
    """Per station and band: peak (m/s), SNR (dB), peak time (s after the catalog start), seconds above 25% of peak."""
    import scipy.signal as ss
    z = np.load(p, allow_pickle=True)
    eid = os.path.basename(p)[:-4]
    i0, npre = int(F.LONG_PRE - 30), int(F.LONG_PRE - 30)
    rows = []
    t_start = pd.Timestamp(str(z["start"])) if "start" in z.files else None
    for x, fs, ns, sc, cha in zip(z["data"], z["fs"], z["stations"], z["scale"], z["channel"]):
        x = np.asarray(x, np.float64)
        if len(x) < (F.LONG_PRE + 60) * fs or np.allclose(x, 0) or not np.isfinite(x).all() or not (np.isfinite(sc) and sc > 0):
            continue
        x = ss.detrend(x)
        if USE_RESP:
            x = ss.detrend(x * ss.windows.tukey(len(x), 0.02))
            v = to_velocity(x, float(fs), str(ns), str(cha), t_start + pd.Timedelta(F.LONG_PRE, "s"))
            if v is None:
                continue
            x, sc = v, 1.0
        for f1, f2 in BANDS:
            if f2 > 0.45 * fs:
                continue
            e = F._rms(ss.sosfiltfilt(ss.butter(4, [f1, f2], "bandpass", fs=fs, output="sos"), x), fs)
            nz = np.median(e[:npre])
            ip = i0 + int(np.argmax(e[i0:]))
            if not nz > 0:
                continue
            rows.append(dict(id=eid, station=str(ns), band=f"{f1}-{f2}", amp=float(e[ip] / sc), snr_db=float(20 * np.log10(e[ip] / nz)),
                             t_peak=float(ip - F.LONG_PRE), dur25=float((e[i0:] >= max(0.25 * e[ip], 2 * nz)).sum())))
    return rows


def amps(procs):
    os.makedirs(W, exist_ok=True)
    files = sorted(os.path.join(CL, "wave_multi", f) for f in os.listdir(os.path.join(CL, "wave_multi")))
    out = []
    with Pool(procs) as pool:
        for i, r in enumerate(pool.imap_unordered(_one, files, chunksize=20)):
            out += r
            if i % 2000 == 0:
                print(f"{i}/{len(files)}", flush=True)
    A = pd.DataFrame(out)
    A.to_parquet(os.path.join(W, "band_amps.parquet"), index=False)
    print(len(A), "event-station-band rows from", A.id.nunique(), "events")


def load(key=True):
    A = pd.read_parquet(os.path.join(W, "band_amps.parquet"))
    S = pd.read_csv(os.path.join(CL, "sample.csv"), usecols=["id", "label", "t0"])
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "lat", "lon", "loc_basis"])
    c["id"] = "v2_" + c.event_id.astype(str)
    A = A.merge(S, on="id").merge(c[["id", "lat", "lon", "loc_basis"]], on="id", how="left")
    st = pd.read_csv(os.path.join(REPO, "data", "trends", "stations.csv")); st["station"] = st.net + "." + st.sta
    A = A.merge(st[["station", "lat", "lon"]].rename(columns={"lat": "slat", "lon": "slon"}), on="station", how="left")
    k = 111.32 * np.cos(np.radians(SUMMIT[0]))
    A["R"] = np.maximum(np.hypot((A.lon - A.slon) * k, (A.lat - A.slat) * 110.57), R_MIN)
    A["az"] = np.degrees(np.arctan2((A.slon - A.lon) * k, (A.slat - A.lat) * 110.57)) % 360
    q = pd.to_datetime(A.t0, utc=True, format="ISO8601").dt.tz_localize(None).dt.to_period("Q").astype(str)
    A["gain"] = gains(A.station, q)
    A["la"] = np.log10(A.amp) - A.gain
    A = add_epoch(A, chan_table(os.path.join(CL, "wave_multi"), os.path.join(W, "chan.parquet")))
    if key and USE_EPOCH:
        A["station"] = epoch_keys(A)
    return A


def fit_band(D, n_spread=N_SPREAD, free_n=False):
    """Least squares for one band: event terms, station terms (mean 0), K (and N if free_n)."""
    from scipy.sparse import csr_matrix, hstack, vstack
    from scipy.sparse.linalg import lsqr
    ev = D.id.astype("category"); st = D.station.astype("category")
    n, ne, ns = len(D), len(ev.cat.categories), len(st.cat.categories)
    r = np.arange(n)
    Ev = csr_matrix((np.ones(n), (r, ev.cat.codes)), shape=(n, ne))
    St = csr_matrix((np.ones(n), (r, st.cat.codes)), shape=(n, ns))
    cols = [Ev, St, csr_matrix(-D.R.to_numpy()[:, None])]
    y = D.la.to_numpy() + (0 if free_n else n_spread * np.log10(D.R.to_numpy()))
    if free_n:
        cols.append(csr_matrix(-np.log10(D.R.to_numpy())[:, None]))
    X = hstack(cols).tocsr()
    crow = csr_matrix(np.r_[np.zeros(ne), np.ones(ns), np.zeros(X.shape[1] - ne - ns)][None, :])  # sum(G) = 0
    Xm, yy = vstack([X, crow]).tocsr(), np.r_[y, 0.0]
    sol = lsqr(Xm, yy, atol=1e-10, btol=1e-10, iter_lim=20000)[0]
    out = dict(S=pd.Series(sol[:ne], ev.cat.categories), G=pd.Series(sol[ne:ne + ns], st.cat.categories), K=float(sol[ne + ns]),
               N=float(sol[ne + ns + 1]) if free_n else n_spread)
    return out


def predict(D, m):
    return m["S"].reindex(D.id).to_numpy() + m["G"].reindex(D.station).to_numpy() - m["N"] * np.log10(D.R.to_numpy()) - m["K"] * D.R.to_numpy()


def binned(R, res, edges):
    b = np.digitize(R, edges) - 1
    return [dict(r=float(np.sqrt(edges[i] * edges[i + 1])), med=round(float(np.median(res[b == i])), 3), n=int((b == i).sum()),
                 q25=round(float(np.percentile(res[b == i], 25)), 3), q75=round(float(np.percentile(res[b == i], 75)), 3))
            for i in range(len(edges) - 1) if (b == i).sum() >= 30]


def fit():
    A = load()
    use = (A.label == "su") & (A.loc_basis == "catalog") & (A.snr_db >= SNR_MIN)
    D0 = A[use].copy()
    D0 = D0[D0.groupby(["id", "band"]).station.transform("size") >= 3]  # >= 3 stations per event and band
    eidx = {e: i for i, e in enumerate(sorted(D0.id.unique()))}
    D0["half"] = D0.id.map(eidx) % 2
    edges = np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 30])
    model, check, spectra = {}, {}, []
    for (f1, f2) in BANDS:
        b = f"{f1}-{f2}"; D = D0[D0.band == b]
        m = fit_band(D); mf = fit_band(D, free_n=True)
        fc = np.sqrt(f1 * f2); Q = np.pi * fc * np.log10(np.e) / (m["K"] * V_KMS) if m["K"] > 0 else None
        model[b] = dict(K=m["K"], N=m["N"], Q=None if Q is None else round(Q, 1), N_free=round(mf["N"], 3), K_free=mf["K"],
                        site=m["G"].round(3).to_dict(), n_rows=len(D), n_events=int(D.id.nunique()))
        # (a) distance-only baseline: event term + spreading only (no site, no attenuation) -> residual vs distance
        y = D.la.to_numpy() + N_SPREAD * np.log10(D.R.to_numpy())
        base = y - pd.Series(y, index=D.index).groupby(D.id).transform("mean").to_numpy()
        res = D.la.to_numpy() - predict(D, m)
        # (b) held-out: fit path + site on even events; for odd events only the event term is estimated (mean of the
        #     path- and site-corrected amplitudes), then residuals
        tr, te = D[D.half == 0], D[D.half == 1]
        mt = fit_band(tr)
        corr = te.la.to_numpy() + mt["N"] * np.log10(te.R.to_numpy()) + mt["K"] * te.R.to_numpy() - mt["G"].reindex(te.station).fillna(0).to_numpy()
        res_te = corr - pd.Series(corr, index=te.index).groupby(te.id).transform("mean").to_numpy()
        yb = te.la.to_numpy() + N_SPREAD * np.log10(te.R.to_numpy())
        base_te = yb - pd.Series(yb, index=te.index).groupby(te.id).transform("mean").to_numpy()
        slope = lambda r, e: float(np.polyfit(np.log10(r), e, 1)[0])
        check[b] = dict(
            before=binned(D.R.to_numpy(), base, edges), after=binned(D.R.to_numpy(), res, edges),
            heldout_before=binned(te.R.to_numpy(), base_te, edges), heldout_after=binned(te.R.to_numpy(), res_te, edges),
            std_before=round(float(np.std(base)), 3), std_after=round(float(np.std(res)), 3),
            std_heldout_before=round(float(np.std(base_te)), 3), std_heldout_after=round(float(np.std(res_te)), 3),
            slope_before=round(slope(D.R.to_numpy(), base), 3), slope_after=round(slope(D.R.to_numpy(), res), 3),
            slope_heldout_after=round(slope(te.R.to_numpy(), res_te), 3),
            site_by_station_heldout=pd.Series(res_te, index=te.index).groupby(te.station).median().round(3).to_dict())
        spectra.append(m["S"].rename("S").reset_index().rename(columns={"index": "id"}).assign(band=b))
        print(b, "K", round(m["K"], 4), "Q", model[b]["Q"], "N free", model[b]["N_free"], "| std", check[b]["std_before"], "->",
              check[b]["std_after"], "held-out", check[b]["std_heldout_before"], "->", check[b]["std_heldout_after"],
              "| slope vs log R", check[b]["slope_before"], "->", check[b]["slope_after"], "held-out", check[b]["slope_heldout_after"], flush=True)
        print("   site", {k.split(".")[1]: round(v, 2) for k, v in sorted(model[b]["site"].items(), key=lambda kv: kv[1])}, flush=True)
    sp = pd.concat(spectra).pivot(index="id", columns="band", values="S")
    sp.to_parquet(os.path.join(W, "source_spectra.parquet"))
    json.dump(dict(model=model, bands=[f"{a}-{b}" for a, b in BANDS], snr_min=SNR_MIN, n_spread=N_SPREAD, v_kms=V_KMS), open(os.path.join(W, "model.json"), "w"), indent=1)
    json.dump(check, open(os.path.join(W, "check.json"), "w"))
    print("FIT_DONE", len(sp), "events with a source spectrum")


def _coda(p):
    """Per station and band: log10 coda RMS (m/s) in CODA_WIN s after the earliest 1-20 Hz station peak, and its SNR."""
    import scipy.signal as ss
    z = np.load(p, allow_pickle=True)
    i0, npre = int(F.LONG_PRE - 30), int(F.LONG_PRE - 30)
    tr = []
    for x, fs, ns, sc in zip(z["data"], z["fs"], z["stations"], z["scale"]):
        x = np.asarray(x, np.float64)
        if len(x) < (F.LONG_PRE + 60) * fs or np.allclose(x, 0) or not np.isfinite(x).all() or not (np.isfinite(sc) and sc > 0):
            continue
        tr.append((ss.detrend(x), float(fs), str(ns), float(sc)))
    if len(tr) < 3:
        return []
    pk = [i0 + int(np.argmax(F._rms(ss.sosfiltfilt(ss.butter(4, [1, min(20, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x), fs)[i0:])) for x, fs, _, _ in tr]
    t0 = min(pk)
    rows = []
    for x, fs, ns, sc in tr:
        for f1, f2 in BANDS:
            if f2 > 0.45 * fs:
                continue
            e = F._rms(ss.sosfiltfilt(ss.butter(4, [f1, f2], "bandpass", fs=fs, output="sos"), x), fs)
            nz = np.median(e[:npre]); c = np.sqrt(np.mean(e[t0 + CODA_WIN[0]: t0 + CODA_WIN[1]] ** 2))
            if nz > 0 and c > 0:
                rows.append(dict(id=os.path.basename(p)[:-4], station=ns, band=f"{f1}-{f2}", coda=float(c / sc), snr_db=float(20 * np.log10(c / nz))))
    return rows


def _coda_wins(p):
    """As _coda, for every window in CODA_WINS: noise-subtracted coda RMS (m/s) and SNR."""
    import scipy.signal as ss
    z = np.load(p, allow_pickle=True)
    i0, npre = int(F.LONG_PRE - 30), int(F.LONG_PRE - 30)
    tr = [(ss.detrend(x), float(fs), str(ns), float(sc)) for x, fs, ns, sc in
          ((np.asarray(x, np.float64), fs, ns, sc) for x, fs, ns, sc in zip(z["data"], z["fs"], z["stations"], z["scale"]))
          if len(x) >= (F.LONG_PRE + 60) * fs and not np.allclose(x, 0) and np.isfinite(x).all() and np.isfinite(sc) and sc > 0]
    if len(tr) < 3:
        return []
    pk = [i0 + int(np.argmax(F._rms(ss.sosfiltfilt(ss.butter(4, [1, min(20, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x), fs)[i0:])) for x, fs, _, _ in tr]
    t0 = min(pk)
    rows = []
    for x, fs, ns, sc in tr:
        for f1, f2 in BANDS:
            if f2 > 0.45 * fs:
                continue
            e = F._rms(ss.sosfiltfilt(ss.butter(4, [f1, f2], "bandpass", fs=fs, output="sos"), x), fs)
            nz = float(np.median(e[:npre]))
            for w0, w1 in CODA_WINS:
                seg = e[t0 + w0: t0 + w1]
                if len(seg) < (w1 - w0) // 2 or not nz > 0:
                    continue
                c2 = float(np.mean(seg ** 2))
                rows.append(dict(id=os.path.basename(p)[:-4], station=ns, band=f"{f1}-{f2}", win=f"{w0}-{w1}",
                                 coda=np.sqrt(max(c2 - nz ** 2, 0.0)) / sc, snr_db=10 * np.log10(c2 / nz ** 2)))
    return rows


def codawin(procs):
    S = pd.read_csv(os.path.join(CL, "sample.csv"), usecols=["id", "label", "t0"])
    files = [os.path.join(CL, "wave_multi", f"{i}.npz") for i in S[S.label == "eq"].id]
    with Pool(procs) as pool:
        C = pd.DataFrame([r for rr in pool.imap_unordered(_coda_wins, files, chunksize=10) for r in rr])
    A = load()
    loc = A[["id", "station", "R"]].drop_duplicates(["id", "station"])
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "loc_basis"]); c["id"] = "v2_" + c.event_id.astype(str)
    C = C.merge(loc, on=["id", "station"]).merge(c[["id", "loc_basis"]], on="id")
    C = C[C.loc_basis == "catalog"]
    C.to_parquet(os.path.join(W, "coda_windows.parquet"), index=False)
    out = []
    for (b, w), D in C[(C.snr_db >= CODA_SNR) & (C.coda > 0)].groupby(["band", "win"]):
        D = D[D.groupby("id").station.transform("size") >= 4]
        if D.id.nunique() < 20:
            out.append(dict(band=b, win=w, n_events=int(D.id.nunique()))); continue
        dm = lambda v: v - v.groupby(D.id).transform("mean")
        lr, lc = dm(np.log10(D.R)), dm(np.log10(D.coda))
        sl = float(np.polyfit(lr, lc, 1)[0])
        # bootstrap over events for the slope
        ids = D.id.unique(); rng = np.random.default_rng(0); bs = []
        g = {k: v.index.to_numpy() for k, v in D.groupby("id")}
        for _ in range(200):
            ix = np.concatenate([g[k] for k in rng.choice(ids, len(ids))])
            bs.append(np.polyfit(lr.loc[ix], lc.loc[ix], 1)[0])
        out.append(dict(band=b, win=w, n_events=int(D.id.nunique()), n_rows=len(D), slope=round(sl, 3),
                        ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                        drop_per_doubling=round(1 - 10 ** (sl * np.log10(2)), 3), spread=round(float(lc.std()), 3)))
        print(out[-1], flush=True)
    json.dump(dict(windows=CODA_WINS, snr=CODA_SNR, result=out), open(os.path.join(W, "coda_windows.json"), "w"), indent=1)
    print("CODAWIN_DONE")


def eq_rows(key=True):
    """Band peaks of the eq anchors with a ComCat hypocentre; R = hypocentral distance (km)."""
    A = pd.read_parquet(os.path.join(W, "band_amps.parquet"))
    S = pd.read_csv(os.path.join(CL, "sample.csv"), usecols=["id", "label", "t0"])
    E = S[S.label == "eq"].copy(); E["t"] = pd.to_datetime(E.t0, utc=True, format="ISO8601")
    cc = pd.read_csv("/data/wsd01/ak287/validate/matches_comcat.csv", low_memory=False, usecols=["id", "latitude", "longitude", "depth", "type", "t0", "tt", "mag"])
    cc = cc[cc.type == "earthquake"].drop_duplicates("id").dropna(subset=["t0", "tt"])
    cc["ta"] = pd.to_datetime(cc.t0, utc=True, format="ISO8601") + pd.to_timedelta(cc.tt, "s")
    m = pd.merge_asof(E.sort_values("t"), cc.sort_values("ta")[["ta", "latitude", "longitude", "depth", "mag"]], left_on="t", right_on="ta",
                      direction="nearest", tolerance=pd.Timedelta(CC_TOL, "s")).dropna(subset=["ta"]).drop_duplicates("ta")
    A = A.merge(m[["id", "t0", "latitude", "longitude", "depth", "mag"]], on="id")
    st = pd.read_csv(os.path.join(REPO, "data", "trends", "stations.csv")); st["station"] = st.net + "." + st.sta
    A = A.merge(st[["station", "lat", "lon", "elev_m"]], on="station")
    k = 111.32 * np.cos(np.radians(SUMMIT[0]))
    A["epi"] = np.hypot((A.longitude - A.lon) * k, (A.latitude - A.lat) * 110.57)
    A["R"] = np.maximum(np.hypot(A.epi, A.depth.clip(lower=0) + A.elev_m / 1000), R_MIN)
    q = pd.to_datetime(A.t0, utc=True, format="ISO8601").dt.tz_localize(None).dt.to_period("Q").astype(str)
    A["gain"] = gains(A.station, q)
    A["la"] = np.log10(A.amp) - A.gain
    A = add_epoch(A[A.epi <= EQ_EPI_MAX], chan_table(os.path.join(CL, "wave_multi"), os.path.join(W, "chan.parquet")))
    if key and USE_EPOCH:
        A["station"] = epoch_keys(A)
    return A


def eqsite():
    A = eq_rows()
    D0 = A[A.snr_db >= SNR_MIN]; D0 = D0[D0.groupby(["id", "band"]).station.transform("size") >= 4]
    eidx = {e: i for i, e in enumerate(sorted(D0.id.unique()))}; D0 = D0.assign(half=D0.id.map(eidx) % 2)
    edges = np.array([1, 3, 5, 8, 12, 18, 25, 40, 60])
    site, out = {}, {}
    for f1, f2 in BANDS:
        b = f"{f1}-{f2}"; D = D0[D0.band == b]
        m1 = fit_band(D, n_spread=1.0); mf = fit_band(D, free_n=True)
        h0, h1 = fit_band(D[D.half == 0], n_spread=1.0), fit_band(D[D.half == 1], n_spread=1.0)
        sts = sorted(set(h0["G"].index) & set(h1["G"].index))
        te = D[D.half == 1]
        corr = te.la + h0["N"] * np.log10(te.R) + h0["K"] * te.R - te.station.map(h0["G"]).fillna(0)
        res = corr - corr.groupby(te.id).transform("mean")
        raw = te.la - te.la.groupby(te.id).transform("mean")
        site[b] = m1["G"].round(3).to_dict()
        out[b] = dict(n_eq=int(D.id.nunique()), n_rows=len(D), K=round(m1["K"], 4), N_free=round(mf["N"], 3), K_free=round(mf["K"], 4),
                      site_vs_freeN=round(float(np.corrcoef(m1["G"], mf["G"].reindex(m1["G"].index))[0, 1]), 3),
                      site_split_half=round(float(np.corrcoef(h0["G"][sts], h1["G"][sts])[0, 1]), 3),
                      site_split_max_diff=round(float((h0["G"][sts] - h1["G"][sts]).abs().max()), 3),
                      heldout_raw=binned(te.R.to_numpy(), raw.to_numpy(), edges), heldout_after=binned(te.R.to_numpy(), res.to_numpy(), edges),
                      std_raw=round(float(raw.std()), 3), std_after=round(float(res.std()), 3))
        print(b, {k: v for k, v in out[b].items() if not k.startswith("heldout")}, flush=True)
        print("   held-out eq residual by distance", [(round(x["r"], 1), x["med"], x["n"]) for x in out[b]["heldout_after"]], flush=True)
        print("   site", {k.split(".")[1]: round(v, 2) for k, v in sorted(site[b].items(), key=lambda kv: kv[1])}, flush=True)
    # su with the eq site terms vs the coda site terms (same held-out complete su events)
    coda_site = json.load(open(os.path.join(W, "coda_site.json")))["site"]
    S = load()
    S = S[(S.label == "su") & (S.loc_basis == "catalog")].copy(); S["cens"] = S.snr_db < SNR_MIN
    S = S[S.groupby(["id", "band"]).cens.transform(lambda c: (~c).sum()) >= 2]
    sidx = {e: i for i, e in enumerate(sorted(S.id.unique()))}; S["half"] = S.id.map(sidx) % 2
    su = {}
    for f1, f2 in BANDS:
        b = f"{f1}-{f2}"; D = S[S.band == b]; su[b] = {}
        cs = pd.Series({k: coda_site[b].get(k.split("@")[0], np.nan) for k in site[b]}).dropna()   # coda terms are per station
        for name, G in [("coda", cs), ("eq", pd.Series(site[b]))]:
            D2 = D[D.station.isin(G.index)]
            mt = fit_censored(D2[D2.half == 0], G)
            te = D2[D2.half == 1]; te = te[te.groupby("id").cens.transform("sum") == 0]; te = te[te.groupby("id").station.transform("size") >= 4]
            c = te.la - te.station.map(G).fillna(0) + mt["N"] * np.log10(te.R) + mt["K"] * te.R
            r = c - c.groupby(te.id).transform("mean")
            bs = r.groupby(te.station).median()
            su[b][name] = dict(K=round(mt["K"], 4), std=round(float(r.std()), 3), n_events=int(te.id.nunique()),
                               max_dist_dev=round(float(max(abs(x["med"]) for x in binned(te.R.to_numpy(), r.to_numpy(), np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 30])))), 3),
                               station_leftover={k.split(".")[1]: round(v, 3) for k, v in bs.items()},
                               max_station_leftover=round(float(bs.abs().max()), 3),
                               by_distance=binned(te.R.to_numpy(), r.to_numpy(), np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 30])))
            x = su[b][name]
            print(b, name, "su: K", x["K"], "spread", x["std"], "worst distance bin", x["max_dist_dev"], "worst station", x["max_station_leftover"],
                  {k: v for k, v in sorted(x["station_leftover"].items(), key=lambda kv: kv[1])}, flush=True)
    json.dump(dict(eq=out, site=site, su=su, n_spread=1.0, epi_max=EQ_EPI_MAX), open(os.path.join(W, "eq_site.json"), "w"), indent=1)
    print("EQSITE_DONE")


def coda(procs):
    S = pd.read_csv(os.path.join(CL, "sample.csv"), usecols=["id", "label", "t0"])
    files = [os.path.join(CL, "wave_multi", f"{i}.npz") for i in S[S.label == "eq"].id]
    with Pool(procs) as pool:
        C = pd.DataFrame([r for rr in pool.imap_unordered(_coda, files, chunksize=10) for r in rr])
    C = C.merge(S, on="id")
    q = pd.to_datetime(C.t0, utc=True, format="ISO8601").dt.tz_localize(None).dt.to_period("Q").astype(str)
    C["gain"] = gains(C.station, q)
    C["la"] = np.log10(C.coda) - C.gain
    C.to_parquet(os.path.join(W, "coda_amps.parquet"), index=False)
    site, info = {}, {}
    for b, D in C[C.snr_db >= CODA_SNR].groupby("band"):
        D = D[D.groupby("id").station.transform("size") >= 3]
        m = fit_band(D.assign(R=1.0), n_spread=0.0)      # event + station terms only (R = 1: no distance terms)
        site[b] = m["G"].round(3).to_dict()
        info[b] = dict(n_events=int(D.id.nunique()), n_rows=len(D), per_station=D.station.value_counts().to_dict())
        print(b, info[b]["n_events"], "eq;", {k.split(".")[1]: round(v, 2) for k, v in sorted(site[b].items(), key=lambda kv: kv[1])}, flush=True)
    json.dump(dict(site=site, info=info, win=CODA_WIN, snr=CODA_SNR), open(os.path.join(W, "coda_site.json"), "w"), indent=1)


def gains(station, quarter):
    """Station x quarter gain terms re-pinned to LO2 (as src/magnitude); station median where a quarter is missing."""
    g = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv")
    lo = g[g.station == "UW.LO2"].set_index("quarter").c
    qs = sorted(g.quarter.unique())
    lo = pd.Series(lo.reindex(qs).to_numpy()).interpolate(method="nearest").ffill().bfill().set_axis(qs)
    g["c"] = g.c - g.quarter.map(lo - lo.mean())
    gq = g.set_index(["station", "quarter"]).c
    out = pd.Series([gq.get((s_, q_), np.nan) for s_, q_ in zip(station, quarter)], index=station.index)
    out = out.fillna(station.map(g.groupby("station").c.median())).fillna(0.0)
    return out if USE_GAIN else out * 0.0


def fit_censored(D, G, n_spread=N_SPREAD, free_n=False):
    """Event terms + K (+ N) with site terms G fixed; rows with cens=True are upper limits (EM on a censored normal)."""
    from scipy.stats import norm
    y0 = (D.la - D.station.map(G).fillna(0.0)).to_numpy(); cens = D.cens.to_numpy(); y = y0.copy()
    lr, R, ids = np.log10(D.R.to_numpy()), D.R.to_numpy(), D.id.to_numpy()
    K, N = 0.0, n_spread
    for it in range(EM_ITER):
        z = y + N * lr + K * R                                  # = S_i + noise
        Sev = pd.Series(z).groupby(ids).transform("mean").to_numpy()
        # within-event regression of (y - S) on -R (and -log R): K (and N)
        yd = y - pd.Series(y).groupby(ids).transform("mean").to_numpy()
        Rd = R - pd.Series(R).groupby(ids).transform("mean").to_numpy()
        ld = lr - pd.Series(lr).groupby(ids).transform("mean").to_numpy()
        if free_n:
            X = np.c_[-ld, -Rd]; N, K = np.linalg.lstsq(X, yd, rcond=None)[0]
        else:
            K = float(np.linalg.lstsq(-Rd[:, None], yd + N * ld, rcond=None)[0][0])
        mu = Sev - N * lr - K * R
        sig = float(np.std((y - mu)[~cens]))
        a = (y0 - mu) / sig                                     # censored: true value below the observed amplitude
        y = np.where(cens, mu - sig * norm.pdf(a) / np.maximum(norm.cdf(a), 1e-12), y0)
    S = pd.Series(y + N * lr + K * R).groupby(ids).mean()
    return dict(S=S, G=G, K=float(K), N=float(N), sigma=sig)


def fit2(site="eq"):
    """site: 'eq' (eq_site.json, default since 30 Nov 2026) or 'coda' (coda_site.json; outputs suffixed _coda)."""
    A = load()
    G = json.load(open(os.path.join(W, "eq_site.json" if site == "eq" else "coda_site.json")))["site"]
    sfx = "" if site == "eq" else "_coda"
    A = A[(A.label == "su") & (A.loc_basis == "catalog") & A.station.isin(set().union(*[set(g) for g in G.values()]))].copy()
    A["cens"] = A.snr_db < SNR_MIN
    A = A[A.groupby(["id", "band"]).cens.transform(lambda c: (~c).sum()) >= 2]  # >= 2 stations above SNR_MIN
    eidx = {e: i for i, e in enumerate(sorted(A.id.unique()))}
    A["half"] = A.id.map(eidx) % 2
    edges = np.array([1, 2, 3, 4, 6, 8, 11, 15, 20, 30])
    model, check, spectra = {}, {}, []
    for (f1, f2) in BANDS:
        b = f"{f1}-{f2}"; D = A[A.band == b]; Gb = pd.Series(G[b])
        m = fit_censored(D, Gb); mf = fit_censored(D, Gb, free_n=True)
        fc = np.sqrt(f1 * f2); Q = np.pi * fc * np.log10(np.e) / (m["K"] * V_KMS) if m["K"] > 0 else None
        mt = fit_censored(D[D.half == 0], Gb)
        te = D[(D.half == 1)]
        te = te[te.groupby("id").cens.transform("sum") == 0]   # complete held-out events: every station above SNR_MIN
        te = te[te.groupby("id").station.transform("size") >= 4]
        corr = te.la.to_numpy() - te.station.map(Gb).fillna(0).to_numpy() + mt["N"] * np.log10(te.R.to_numpy()) + mt["K"] * te.R.to_numpy()
        res = corr - pd.Series(corr, index=te.index).groupby(te.id).transform("mean").to_numpy()
        raw = te.la.to_numpy()
        res0 = raw - pd.Series(raw, index=te.index).groupby(te.id).transform("mean").to_numpy()   # no correction at all
        sl = lambda r, e: round(float(np.polyfit(np.log10(r), e, 1)[0]), 3)
        model[b] = dict(K=round(m["K"], 5), N=m["N"], Q=None if Q is None else round(Q, 1), N_free=round(mf["N"], 3), K_free=round(mf["K"], 5),
                        sigma=round(m["sigma"], 3), n_rows=len(D), n_cens=int(D.cens.sum()), n_events=int(D.id.nunique()))
        check[b] = dict(raw=binned(te.R.to_numpy(), res0, edges), after=binned(te.R.to_numpy(), res, edges),
                        std_raw=round(float(np.std(res0)), 3), std_after=round(float(np.std(res)), 3),
                        slope_raw=sl(te.R.to_numpy(), res0), slope_after=sl(te.R.to_numpy(), res), n_events=int(te.id.nunique()),
                        by_station=pd.Series(res, index=te.index).groupby(te.station).median().round(3).to_dict())
        spectra.append(m["S"].rename("S").rename_axis("id").reset_index().assign(band=b))
        print(b, "K", model[b]["K"], "Q", model[b]["Q"], "| N free", model[b]["N_free"], "K free", model[b]["K_free"],
              "| censored rows", model[b]["n_cens"], "of", len(D), "| held-out complete events", check[b]["n_events"],
              "std", check[b]["std_raw"], "->", check[b]["std_after"], "slope vs log R", check[b]["slope_raw"], "->", check[b]["slope_after"], flush=True)
        print("   residual by distance", [(round(x["r"], 1), x["med"]) for x in check[b]["after"]], flush=True)
        print("   residual by station", {k.split(".")[1]: v for k, v in check[b]["by_station"].items()}, flush=True)
    sp = pd.concat(spectra).pivot(index="id", columns="band", values="S")
    sp.to_parquet(os.path.join(W, f"source_spectra{sfx}.parquet"))
    json.dump(dict(model=model, site=G, site_source=site, bands=[f"{a}-{b}" for a, b in BANDS], snr_min=SNR_MIN, n_spread=N_SPREAD, v_kms=V_KMS),
              open(os.path.join(W, f"model2{sfx}.json"), "w"), indent=1)
    json.dump(check, open(os.path.join(W, f"check2{sfx}.json"), "w"))
    print("FIT2_DONE", len(sp), "events with a source spectrum")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["amps", "fit", "coda", "fit2", "fit2coda", "codawin", "eqsite"])
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    {"amps": lambda: amps(a.procs), "fit": fit, "coda": lambda: coda(a.procs), "fit2": fit2, "fit2coda": lambda: fit2("coda"), "codawin": lambda: codawin(a.procs), "eqsite": eqsite}[a.step]()
