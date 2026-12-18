"""Fast, standalone reproduction of AmpLoc's corrected station amplitudes and grid location.

Reproduces the code path that src/run_amploc_batch.py drives (run_amp_config ->
run_all_amp_locs -> create_masked_streams -> locgrid.parallel_grid_locs ->
subset_grid_loc_ls) for the Rainier config (rainier_config_full.yaml: 3 and 6 Hz,
Q 200, beta 3.5 km/s, sara_int 15 s, snr_gate false, LS fit, no culling), but in
numpy, with the instrument response evaluated once per channel epoch and reused,
one FFT of the raw data shared by both frequency bands, and a vectorised grid fit.

Amplitude pipeline (per station, per frequency, see AmpLoc amp_processing.py):
  noise block  [noise_start - 2*sara_int, noise_stop + 2*sara_int]
  signal block [signal_start - 2*sara_int, signal_stop + 2*sara_int]
  each block, separately: slice -> drop if gappy (masked) -> drop if clipped
  (waveform_utils.detect_clip) -> drop if dead analog -> remove_response(VEL,
  pre_filt=(0.8 fmin, fmin, fmax, 1.2 fmax), water_level 60, demean, cosine taper
  5 s / block length) -> resample to 50 Hz (obspy FFT resample, Hann window, also
  applied when the trace is already 50 Hz) -> |hilbert| envelope -> median over
  non-overlapping sara_int windows from the block start -> trim to the window.
  noise = median of the noise-window medians; station correction: divide amplitude
  and noise by the factor in <region>Corrections_M<key>_<freq>.txt (stations not in
  the file are left uncorrected); amplitude for window t = the median sample at t;
  snr = amplitude / noise.

Usage
-----
    from amploc_fast import AmpLocSetup, amploc_amplitudes, locate_windows, pick_first_strongest
    S = AmpLocSetup()                                    # Rainier config, corrections, inventory
    amps = amploc_amplitudes(st, windows, S)             # st: raw counts, any stations
    locs = locate_windows(amps, S)                       # one row per (window, freq) located
    sel = pick_first_strongest(locs, freq=6)             # AmpLoc-first and amp_max windows
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import yaml
from obspy import Stream, Trace, UTCDateTime, read_inventory
from obspy.core.compatibility import round_away
from obspy.geodetics import gps2dist_azimuth
from obspy.signal.invsim import cosine_sac_taper, cosine_taper, invert_spectrum
from obspy.signal.util import _npts2nfft
from scipy.fftpack import hilbert, irfft, rfft
from scipy.signal import get_window

HERE = os.path.dirname(os.path.abspath(__file__))
AMPLOC_ROOT = os.path.join(os.path.dirname(HERE), 'amploc-1.0.0')
DEFAULT_CONFIG = os.path.join(AMPLOC_ROOT, 'config', 'rainier_config_full.yaml')
DEFAULT_INVENTORY = os.path.join(HERE, 'rainier_amploc_response.xml')   # EarthScope, response level
RESAMPLE_HZ = 50.0          # amp_processing.get_processed_stream: stream.resample(50.0)
TAPER_S = 5.0               # get_processed_stream(taper=5.0) -> taper_fraction = 5 / block length
WATER_LEVEL = 60.0          # obspy remove_response default (AmpLoc does not override it)
PICK_TOL = 5.0              # locgrid.parallel_grid_locs: tr.slice(t - 5, t + 5, nearest_sample=False)

try:
    from pyproj import Geod
    _GEOD = Geod(ellps='WGS84')
except Exception:  # noqa: BLE001
    _GEOD = None


# ------------------------------------------------------------------------------ setup
@dataclass
class AmpLocSetup:
    """Everything AmpLoc reads from its working dir + config, loaded once."""
    config: str = DEFAULT_CONFIG
    working_dir: str = AMPLOC_ROOT
    inventory: object = DEFAULT_INVENTORY
    cfg: dict = field(init=False)

    def __post_init__(self):
        cfg = yaml.safe_load(open(self.config))
        self.cfg = cfg
        region = cfg['region']
        rpath = os.path.join(self.working_dir, 'data', region)
        self.freqs = list(cfg['freq'])
        self.band = {f: (lo, hi) for f, lo, hi in zip(cfg['freq'], cfg['fmin'], cfg['fmax'])}
        self.sara_int = float(cfg['sara_int'])
        self.noise_window = float(cfg['noise_window'])
        self.Q, self.beta = float(cfg['Q'][0]), float(cfg['beta'][0])
        self.min_stas = int(cfg.get('min_stas', 3))
        self.restrict_slope = list(cfg['restrict_slope'])
        self.remove_clip = bool(cfg.get('remove_clip'))
        self.snr_gate = bool(cfg.get('snr_gate', True))
        self.snr_thresh = float(cfg['snr'])
        if self.snr_gate:
            raise NotImplementedError('only the snr_gate: false path is reproduced')
        if cfg['res_method'] != 'LS' or cfg['cull_residuals'] or cfg['cull_leverage']:
            raise NotImplementedError('only the plain LS fit (no culling) is reproduced')
        if cfg.get('percent_threshold', 0) > 0.0001 or cfg.get('rotate', 0.0) != 0.0:
            raise NotImplementedError('percent_threshold > 0 / rotated grids not reproduced')
        # station file: NSLC -> (lat, lon, elev km); its order is the processing order
        self.sta = {}
        for line in open(os.path.join(rpath, cfg['sta_file'])):
            if line[0] != '#':
                n, la, lo, el = line.strip().split('\t')
                self.sta[n] = (float(la), float(lo), float(el) / 1000)
        # stations AmpLoc processes = fetched (config nslc) AND in the station file
        want = set(cfg['nslc'])
        self.nslc = [n for n in self.sta if n in want]
        # corrections: divide by factor; absent station -> uncorrected
        self.corr = {}
        for f in self.freqs:
            p = os.path.join(rpath, 'corrections', f"{region}Corrections_M{cfg['method_key']}_{f}.txt")
            d = {}
            if os.path.isfile(p):
                for line in open(p):
                    k, c, _, _ = line.strip().split('\t')
                    d[k] = float(c)
            self.corr[f] = d
        if isinstance(self.inventory, str):
            self.inventory = read_inventory(self.inventory)
        self._epochs = {}
        for net in self.inventory:
            for st in net:
                for ch in st:
                    sid = f'{net.code}.{st.code}.{ch.location_code}.{ch.code}'
                    self._epochs.setdefault(sid, []).append(ch)
        self._resp = {}      # (sid, epoch start, delta, nfft) -> inverted response
        self._pf = {}        # (delta, nfft, prefilt) -> frequency taper
        self._hann = {}      # npts -> resample window
        # grid (config GRID PARAMETERS)
        self.grid = dict(clat=cfg['grid_center_lat'], clon=cfg['grid_center_lon'], dep=cfg['dep'],
                         xdim=cfg['xdim'], ydim=cfg['ydim'], zdim=cfg['zdim'], xdelta=cfg['xdelta'],
                         ydelta=cfg['ydelta'], zdelta=cfg['zdelta'], subset=bool(cfg['subset_grid']),
                         ndelta=float(cfg['n_delta']) if cfg['subset_grid'] else 3.0,
                         decfac=float(cfg['decfac_delta']) if cfg['subset_grid'] else 2.0)
        g = self.grid
        self.latvec, self.lonvec, self.depvec = build_grid(g['clon'], g['clat'], g['dep'], g['xdim'], g['ydim'],
                                                           g['zdim'], g['xdelta'], g['ydelta'], g['zdelta'])
        self.sta_names = list(self.sta)
        self.sta_index = {n: i for i, n in enumerate(self.sta_names)}
        sla = np.array([self.sta[n][0] for n in self.sta_names])
        slo = np.array([self.sta[n][1] for n in self.sta_names])
        self.sta_el = np.array([self.sta[n][2] for n in self.sta_names])
        self.sta_lat, self.sta_lon = sla, slo
        # coarse grid: epicentral km (nlat, nlon, nsta), the 3-D radius adds depth per node
        self.coarse_epi = epi_km(self.latvec, self.lonvec, sla, slo)

    # -- response, cached per channel epoch
    def inv_response(self, sid, t, delta, nfft):
        ch = None
        for c in self._epochs.get(sid, []):
            if c.start_date <= t and (c.end_date is None or t <= c.end_date):
                ch = c
                break
        if ch is None:
            return None
        key = (sid, ch.start_date.ns, delta, nfft)
        r = self._resp.get(key)
        if r is None:
            fr, _ = ch.response.get_evalresp_response(delta, nfft, output='VEL')
            invert_spectrum(fr, WATER_LEVEL)
            r = self._resp[key] = fr
        return r

    def prefilt(self, delta, nfft, pf):
        key = (delta, nfft, pf)
        w = self._pf.get(key)
        if w is None:
            freqs = np.linspace(0, 0.5 / delta, nfft // 2 + 1)    # get_evalresp_response frequencies
            w = self._pf[key] = cosine_sac_taper(freqs, flimit=pf)
        return w

    def hann(self, npts):
        w = self._hann.get(npts)
        if w is None:
            w = self._hann[npts] = np.fft.ifftshift(get_window('hann', npts))[:npts // 2 + 1]
        return w


# ------------------------------------------------------------------------- geometry
def build_grid(lon0, lat0, depth0, xdim, ydim, zdim, xdelta, ydelta, zdelta):
    """amp_predict.build_grid (rotate 0): lat, lon, depth vectors."""
    lon_km = gps2dist_azimuth(lat0, lon0, lat0, lon0 + 1)[0] / 1000.0
    lon_dim = (xdim / lon_km) / 2
    londelta = np.round(xdelta / lon_km, 5)
    lonvec = np.arange(lon0 - lon_dim, lon0 + lon_dim + londelta, londelta)
    lat_km = gps2dist_azimuth(lat0, lon0, lat0 + 1, lon0)[0] / 1000.0
    lat_dim = (ydim / lat_km) / 2
    latdelta = np.round(ydelta / lat_km, 5)
    latvec = np.arange(lat0 - lat_dim, lat0 + lat_dim + latdelta, latdelta)
    depvec = np.arange(depth0, depth0 + zdim + zdelta, zdelta)
    return latvec, lonvec, depvec


def epi_km(latvec, lonvec, sla, slo):
    """Ellipsoidal epicentral distance (km), shape (nlat, nlon, nsta)."""
    LA, LO = np.meshgrid(latvec, lonvec, indexing='ij')
    shp = LA.shape + (len(sla),)
    a = np.broadcast_to(LA[..., None], shp).ravel()
    b = np.broadcast_to(LO[..., None], shp).ravel()
    c = np.broadcast_to(sla, shp).ravel()
    d = np.broadcast_to(slo, shp).ravel()
    if _GEOD is not None:
        _, _, m = _GEOD.inv(b, a, d, c)
    else:
        m = np.array([gps2dist_azimuth(*q)[0] for q in zip(a, b, c, d)])
    return (np.asarray(m) / 1000.0).reshape(shp)


# ------------------------------------------------------------------------ amplitudes
def _clipped(tr):
    """waveform_utils.detect_clip."""
    s = tr.stats
    if s.channel in ('EHZ', 'EHN', 'EHE', 'EH1', 'EH2', 'SHZ', 'SHN', 'SHE') and s.network in ('UW', 'NC'):
        m = np.abs(tr.data - tr.data.mean()).max()
        if s.station in ('RER', 'MBW', 'GPW', 'RPW', 'RVC', 'STAR') and s.location == '01':
            return 32500.0 < m < 33000.0
        return 2000.0 < m < 2500.0
    return False


def _dead(tr):
    """waveform_utils.detect_dead_analog."""
    if tr.stats.channel in ('BHZ', 'BHN', 'BHE', 'HHZ', 'HHN', 'HHE'):
        return False
    d = tr.data
    return (d.max() - d.min()) <= 50 and np.std(d) <= 5


def _resample(x, sr, S):
    """obspy Trace.resample(50.0) (window='hann', no_filter=True), verbatim."""
    npts = len(x)
    factor = sr / RESAMPLE_HZ
    X = rfft(x)
    X = np.insert(X, 1, 0.0)
    if npts % 2 == 0:
        X = np.append(X, [0])
    xr, xi = X[::2], X[1::2]
    w = S.hann(npts)
    xr = xr * w
    xi = xi * w
    num = max(int(npts / factor), 1)
    df = 1.0 / (npts / sr)
    dlf = 1.0 / num * RESAMPLE_HZ
    f = df * np.arange(0, npts // 2 + 1, dtype=np.int32)
    nlf = num // 2 + 1
    lf = dlf * np.arange(0, nlf, dtype=np.int32)
    ly = np.zeros(2 * nlf)
    ly[::2] = np.interp(lf, f, xr)
    ly[1::2] = np.interp(lf, f, xi)
    ly = np.delete(ly, 1)
    if num % 2 == 0:
        ly = np.delete(ly, -1)
    return irfft(ly) * (float(num) / float(npts))


def _window_medians(env, sara):
    """sara_utils.median_filter: obspy Trace.slide(sara, sara), no partial windows.

    Window k covers samples [k*n, min(k*n + n, last)] inclusive (nearest-sample slice).
    """
    npts = len(env)
    dt = 1.0 / RESAMPLE_HZ
    t_end = (npts - 1) * dt
    starts = np.arange(0.0, t_end - 0.001 * sara, sara)
    out = []
    for s in starts:
        e = min(s + sara, t_end)
        if abs(e - s) <= 0.999 * sara:
            continue
        i0 = round_away(s / dt)
        i1 = npts - 1 - round_away((t_end - e) / dt)
        out.append(np.median(env[i0:i1 + 1]))
    return np.array(out)


def _envelope_block(sl, taper_len, S, freqs):
    """One block (noise or signal) of get_processed_stream for one already-sliced trace.

    Returns (T0, {freq: medians}) or None when AmpLoc would discard the trace.
    """
    if sl is None or sl.stats.npts == 0:
        return None
    if isinstance(sl.data, np.ma.MaskedArray):
        if np.ma.is_masked(sl.data):
            return None
        sl.data = sl.data.data
    if S.remove_clip and _clipped(sl):
        return None
    if _dead(sl):
        return None
    x = sl.data.astype(np.float64)
    npts = len(x)
    x -= x.mean()
    x *= cosine_taper(npts, TAPER_S / taper_len, sactaper=True, halfcosine=False)
    nfft = _npts2nfft(npts)
    delta = sl.stats.delta
    ir = S.inv_response(sl.id, sl.stats.starttime, delta, nfft)
    if ir is None:
        return None
    X = np.fft.rfft(x, n=nfft)
    out = {}
    for f in freqs:
        lo, hi = S.band[f]
        pf = (lo - lo * 0.2, lo, hi, hi + hi * 0.2)
        Y = X * S.prefilt(delta, nfft, pf) * ir
        Y[-1] = abs(Y[-1]) + 0.0j
        y = np.fft.irfft(Y)[0:npts]
        y = _resample(y, sl.stats.sampling_rate, S)
        env = np.sqrt(y ** 2 + hilbert(y) ** 2)
        out[f] = _window_medians(env, S.sara_int)
    return sl.stats.starttime, out


def _snap(first, a, b):
    """obspy Stream.slice/trim(nearest_sample=True): bounds moved onto the FIRST trace's sample grid.

    AmpLoc slices its fetched stream (sorted by id by get_waveform_data's merge) this way, so the
    alphabetically first station's sample phase sets every station's block start/end.
    """
    s = first.stats
    a2 = s.starttime + round_away((a - s.starttime) * s.sampling_rate) * s.delta
    b2 = s.endtime + round_away((b - s.endtime) * s.sampling_rate) * s.delta
    return a2, b2


def _fetch(traces, ids, a, b):
    """get_data(): per-id Trace.slice of the fetch window, sorted as Stream.merge leaves it."""
    out = []
    for sid in ids:
        tr = traces.get(sid)
        if tr is None:
            continue
        sl = tr.slice(a, b)
        if sl.stats.npts:
            out.append(sl)
    out.sort(key=lambda t: (t.stats.network, t.stats.station, t.stats.location, t.stats.channel,
                            t.stats.starttime, t.stats.endtime))
    return {t.id: t for t in out}, (out[0] if out else None)


def _trim_range(T0, nmed, a, b, sara):
    """Sample indices k (time T0 + k*sara) that survive trim(a, b, pad=True) on the median trace."""
    kmin = round_away((a - T0) / sara)
    last = nmed - 1
    t_last = T0 + last * sara
    if b < t_last:
        kmax = last - round_away((t_last - b) / sara)
    else:
        kmax = last + round_away((b - t_last) / sara)
    return kmin, kmax


def amploc_amplitudes(st, windows, S: AmpLocSetup | None = None, freqs=None, noise=None,
                      gap_fill='auto', any_location='auto') -> pd.DataFrame:
    """AmpLoc's corrected per-station amplitudes and SNRs.

    st       : obspy Stream, raw counts, covering [first window - noise_window - 2*sara_int,
               last window + 3*sara_int]. Responses come from S.inventory (the same EarthScope
               StationXML AmpLoc's attach_metadata fetches).
    windows  : window start times (UTCDateTime or anything UTCDateTime accepts), each sara_int
               long. Consecutive starts sara_int apart form one block = one AmpLoc
               run_amp_config(signal_start=first, signal_stop=last + sara_int) call.
    noise    : None -> trailing noise window (block start - noise_window, block start), as in
               run_amploc_batch.py and surfcat esec_amploc.py; or a (start, stop) tuple.
    gap_fill : None -> traces with gaps are merged masked and dropped (PNWstore path);
               'latest' -> gaps filled with the last value (FDSN path, waveform_utils merge);
               'auto' -> None before 2023 (PNWstore served the batch), 'latest' from 2023 (EarthScope).
    any_location : a blank-location config NSLC also takes other location codes of that
               station/channel (e.g. UW.FMW.01.EHZ) when they are in the station file, because the
               PNWstore adapter does not pass an empty location to its query; FDSN asks for '--'
               only. 'auto' -> True before 2023, False from 2023.

    Returns one row per (window, freq, station) with columns: win (index into `windows`),
    win_start, freq, nslc, scnl (AmpLoc's 'STA.CHAN.NET.LOC' key), amp (corrected, m/s, full
    precision; the DB rounds to 1e-9), snr, noise (corrected), corr (factor or NaN),
    amp_raw (uncorrected).
    """
    S = S or AmpLocSetup()
    freqs = list(freqs or S.freqs)
    sara = S.sara_int
    buf = 2 * sara
    wins = [UTCDateTime(w) for w in windows]
    order = np.argsort([w.timestamp for w in wins], kind='stable')
    blocks, cur = [], [order[0]]
    for i in order[1:]:
        if abs((wins[i] - wins[cur[-1]]) - sara) < 1e-3:
            cur.append(i)
        else:
            blocks.append(cur)
            cur = [i]
    blocks.append(cur)

    # only the span AmpLoc fetches (get_data: block +/- (2*sara_int + 60 s)) is copied, so day-long
    # input streams are cheap; Trace.slice keeps each trace's own sample grid
    a0 = min(wins) - S.noise_window - buf - 61 if noise is None else min(UTCDateTime(noise[0]), min(wins)) - buf - 61
    b0 = max(wins) + sara + buf + 61
    st = Stream([t for t in (tr.slice(a0, b0) for tr in st) if t.stats.npts]).copy()
    for tr in st:
        if tr.stats.location in ('--', '  '):
            tr.stats.location = ''
    pnwstore_era = wins[order[0]] < UTCDateTime(2023, 1, 1)
    if gap_fill == 'auto':
        gap_fill = None if pnwstore_era else 'latest'
    if any_location == 'auto':
        any_location = pnwstore_era
    st.merge(method=1, fill_value=gap_fill)
    traces = {tr.id: tr for tr in st}
    # ids AmpLoc fetches (config nslc, in order) ...
    fetch_ids = []
    for n in S.cfg['nslc']:
        net, sta, loc, cha = n.split('.')
        ids = [n]
        if any_location and loc == '':
            ids += sorted(i for i in traces if i != n and i.split('.')[0] == net and i.split('.')[1] == sta
                          and i.split('.')[3] == cha)
        fetch_ids += [i for i in ids if i not in fetch_ids]
    # ... and processes (station-file order, which is also the trace order AmpLoc keeps)
    proc_ids = [n for n in S.sta if n in fetch_ids]

    rows = []
    for blk in blocks:
        ss = wins[blk[0]]
        se = wins[blk[-1]] + sara
        ns, ne = (ss - S.noise_window, ss) if noise is None else (UTCDateTime(noise[0]), UTCDateTime(noise[1]))
        # create_masked_streams: one fetch when signal_start - noise_stop < 60 s, then Stream.slice
        if ss - ne < 60:
            got, first = _fetch(traces, fetch_ids, ns - buf - 60, se + buf + 60)
            if first is None:
                continue
            na, nb_ = _snap(first, ns - buf, ne + buf)
            sa, sb_ = _snap(first, ss - buf, se + buf)
            nsl = {i: t.slice(na, nb_) for i, t in got.items()}
            ssl = {i: t.slice(sa, sb_) for i, t in got.items()}
        else:
            nsl, _ = _fetch(traces, fetch_ids, ns - buf - 60, ne + buf + 60)
            ssl, _ = _fetch(traces, fetch_ids, ss - buf - 60, se + buf + 60)
        for sid in proc_ids:
            nb = _envelope_block(nsl.get(sid), (ne + buf) - (ns - buf), S, freqs)
            if nb is None:
                continue
            sb = _envelope_block(ssl.get(sid), (se + buf) - (ss - buf), S, freqs)
            if sb is None:
                continue
            net, sta, loc, cha = sid.split('.')
            for f in freqs:
                # noise: median over the trimmed (zero padded) noise-window samples
                T0n, med = nb[0], nb[1][f]
                k0, k1 = _trim_range(T0n, len(med), ns, ne, sara)
                if k1 < k0:
                    continue
                vals = [med[k] if 0 <= k < len(med) else 0.0 for k in range(k0, k1 + 1)]
                nz = float(np.median(vals))
                c = S.corr[f].get(sid)
                fac = 1.0 / c if c is not None else 1.0
                T0s, meds = sb[0], sb[1][f]
                j0, j1 = _trim_range(T0s, len(meds), ss, se, sara)
                for i in blk:
                    t = wins[i]
                    # the one median sample whose time is in [t - 5, t + 5]
                    k = int(np.ceil(round((t - PICK_TOL - T0s) / sara, 7)))
                    if not (j0 <= k <= j1) or T0s + k * sara > t + PICK_TOL:
                        continue
                    v = float(meds[k]) if 0 <= k < len(meds) else 0.0
                    a = abs(v * fac)
                    nzc = nz * fac
                    rows.append(dict(win=int(i), win_start=str(t), freq=f, nslc=sid, scnl=f'{sta}.{cha}.{net}.{loc}',
                                     amp=a, snr=(v * fac) / nzc if nzc else np.nan, noise=nzc,
                                     corr=c if c is not None else np.nan, amp_raw=abs(v)))
    return pd.DataFrame(rows, columns=['win', 'win_start', 'freq', 'nslc', 'scnl', 'amp', 'snr', 'noise', 'corr', 'amp_raw'])


# ------------------------------------------------------------------------------- fit
def _ls_surface(epi, el, lnA, deps, B, n_min, slope_lim):
    """R^2 (AmpLoc 'residual') of ln A + B r = c + s ln r at every node; 0 where invalid.

    epi: (..., n) epicentral km; returns res (..., ndep), slope, intercept.
    """
    r = np.sqrt(epi[..., None, :] ** 2 + (deps[:, None] + el[None, :]) ** 2)    # (..., ndep, n)
    x = np.log(r)
    y = lnA + B * r
    xm, ym = x.mean(-1, keepdims=True), y.mean(-1, keepdims=True)
    dx, dy = x - xm, y - ym
    sxx, syy, sxy = (dx * dx).sum(-1), (dy * dy).sum(-1), (dx * dy).sum(-1)
    with np.errstate(divide='ignore', invalid='ignore'):
        slope = sxy / sxx
        r2 = sxy ** 2 / (sxx * syy)
    ok = (slope < 0) & (slope >= slope_lim[0]) & (slope <= slope_lim[1])
    res = np.where(ok, r2, 0.0) if lnA.size >= max(n_min, 2) else np.zeros_like(r2)
    icpt = ym[..., 0] - slope * xm[..., 0]
    return res, slope, icpt


def fit_window(nslc, amp, S: AmpLocSetup, freq):
    """AmpLoc's LS grid location for one window/frequency (subset_grid_loc_ls).

    Returns dict(latitude, longitude, depth, residual (R^2, = 1 - misfit), misfit, amplitude (a0),
    n_sta, delta, gap, coarse_*) or None when AmpLoc stores nothing (n < min_stas or max R^2 < 0.1).
    """
    idx = np.array([S.sta_index[n] for n in nslc])
    amp = np.asarray(amp, float)
    if len(idx) < S.min_stas:
        return None
    if not np.all(np.isfinite(amp) & (amp > 0)):
        # ln(0) makes every node NaN; AmpLoc then raises in amp_locate_grid_ls (empty best_loc)
        return dict(error='nonpositive_amp')
    B = np.pi * freq / (S.Q * S.beta)
    lnA, el = np.log(amp), S.sta_el[idx]
    res, _, _ = _ls_surface(S.coarse_epi[..., idx], el, lnA, S.depvec, B, S.min_stas, S.restrict_slope)
    flat = res.ravel()                       # C order = product(latvec, lonvec, depvec)
    kb = int(np.argmax(flat))
    if not flat[kb] >= 0.1:
        return None
    ia, io, iz = np.unravel_index(kb, res.shape)
    clat, clon, cdep = S.latvec[ia], S.lonvec[io], S.depvec[iz]
    out = dict(coarse_lat=clat, coarse_lon=clon, coarse_depth=cdep, coarse_residual=float(flat[kb]))
    g = S.grid
    if g['subset']:
        up = cdep - (g['zdelta'] * g['ndelta'] / 2)
        up = max(up, S.depvec[0])
        la, lo, de = build_grid(clon, clat, up, g['xdelta'] * g['ndelta'], g['ydelta'] * g['ndelta'],
                                g['zdelta'] * g['ndelta'], g['xdelta'] / g['decfac'], g['ydelta'] / g['decfac'],
                                g['zdelta'] / g['decfac'])
        epi = epi_km(la, lo, S.sta_lat[idx], S.sta_lon[idx])
        res, slope, icpt = _ls_surface(epi, el, lnA, de, B, S.min_stas, S.restrict_slope)
        flat = res.ravel()
        kb = int(np.argmax(flat))
        if not flat[kb] >= 0.1:
            return None
        ia, io, iz = np.unravel_index(kb, res.shape)
        lat, lon, dep = la[ia], lo[io], de[iz]
        a0 = float(np.exp(icpt.ravel()[kb]))
        e = epi[ia, io]
    else:
        lat, lon, dep = clat, clon, cdep
        _, slope, icpt = _ls_surface(S.coarse_epi[ia, io][..., idx][None], el, lnA, np.array([cdep]), B,
                                     S.min_stas, S.restrict_slope)
        a0 = float(np.exp(icpt.ravel()[0]))
        e = S.coarse_epi[ia, io, idx]
    if _GEOD is not None:
        az = np.asarray(_GEOD.inv(np.full(len(idx), lon), np.full(len(idx), lat), S.sta_lon[idx], S.sta_lat[idx])[0])
    else:
        az = np.array([gps2dist_azimuth(lat, lon, a, b)[1] for a, b in zip(S.sta_lat[idx], S.sta_lon[idx])])
    az = np.sort(az % 360.0)
    gap = float(np.max(np.append(np.diff(az), 360 - az[-1] + az[0]))) if len(az) > 1 else np.nan
    out.update(latitude=float(lat), longitude=float(lon), depth=float(dep), residual=float(flat[kb]),
               misfit=float(1 - flat[kb]), amplitude=a0, n_sta=int(len(idx)), delta=float(e.min()), gap=gap)
    return out


def locate_windows(amps: pd.DataFrame, S: AmpLocSetup, freqs=None) -> pd.DataFrame:
    """Fit every (win, freq) group of amploc_amplitudes() output; one row per located window.

    Columns as AmpLoc's amp_loc table (latitude, longitude, depth, residual, amplitude = a0,
    n_sta, delta, gap) plus misfit = 1 - residual and the coarse-grid node. Rows that AmpLoc
    would not store (too few stations, max R^2 < 0.1) are omitted; rows where AmpLoc would raise
    (a zero amplitude) are kept with error='nonpositive_amp'.
    """
    rows = []
    for (w, f), g in amps.groupby(['win', 'freq'], sort=True):
        if freqs is not None and f not in freqs:
            continue
        g = g.drop_duplicates('nslc')
        r = fit_window(g.nslc.values, g.amp.values, S, f)
        if r is None:
            continue
        r.update(win=int(w), win_start=g.win_start.iloc[0], freq=f)
        rows.append(r)
    return pd.DataFrame(rows)


def pick_first_strongest(locs: pd.DataFrame, freq=6, by=None) -> pd.DataFrame:
    """surfcat esec_diag.py / esec_combine.py window choice, per event.

    first     = earliest located window at `freq` (amp6.groupby(eventid).win.idxmin())
    strongest = located window at `freq` with the largest AmpLoc 'amplitude' (a0 = exp of the
                fit intercept, rounded to 1e-9 as in the DB; ties -> earliest), i.e. amp_max.
    `by` names the event-id column(s) when `locs` holds several events.
    """
    d = locs[(locs.freq == freq) & locs.latitude.notna()].copy()
    d['amp_db'] = d.amplitude.round(9)
    keys = by if by is not None else (lambda _: 0)
    out = []
    for k, g in d.groupby(keys, sort=True):
        g = g.sort_values('win')
        f = g.iloc[0]
        m = g.loc[g.amp_db.idxmax()]
        out.append(dict(key=k, first_win=int(f.win), first_lat=f.latitude, first_lon=f.longitude,
                        first_depth=f.depth, first_misfit=f.misfit, strongest_win=int(m.win),
                        strongest_lat=m.latitude, strongest_lon=m.longitude, strongest_depth=m.depth,
                        strongest_misfit=m.misfit, strongest_a0=m.amplitude))
    return pd.DataFrame(out)


def locate_event(st, windows, S: AmpLocSetup | None = None, **kw):
    """Convenience: amplitudes + fits + timings for one event."""
    S = S or AmpLocSetup()
    t0 = time.perf_counter()
    amps = amploc_amplitudes(st, windows, S, **kw)
    t1 = time.perf_counter()
    locs = locate_windows(amps, S) if len(amps) else pd.DataFrame()
    t2 = time.perf_counter()
    return amps, locs, dict(t_amp=t1 - t0, t_fit=t2 - t1)
