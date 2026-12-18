"""Envelope-based location inputs, as surfcat's ESEC test computes them (scripts/esec_enveloc.py envelopes,
scripts/esec_diag.py env), from an obspy Stream instead of an event file.

  envelopes(st, start, coords)  vertical, gap-free traces (HH > BH > EH), start-20 .. +200 s, demean, 5 s taper,
                                50 Hz, 1-8 Hz, kept if robust envelope SNR >= 5; envelope, 5 Hz, 0.2 Hz lowpass, 10 s
                                trimmed at each end -> (filtered, envelope stream or None if < 3 traces)
  env_times(e, start)           per station: envelope onset (first sample above noise + 0.2 (peak - noise)), peak,
                                energy centroid, peak over noise; times in s after start
  xcor(e)                       enveloc XCOR location (lat, lon, depth) or None; needs the enveloc env

`start` is the event onset: the ESEC start, or tref - 25 s for catalog events.
"""
import contextlib, io
import numpy as np
from obspy import Stream
from obspy.core.util import AttribDict
from obspy.signal.filter import envelope
from scipy.signal import hilbert

PRE, POST = 20, 200
FREQMIN, FREQMAX, LOWPASS, DT = 1.0, 8.0, 0.2, 10
FS_WF, FS_ENV, SNR_MIN = 50.0, 5.0, 5.0
PREF = ["HH", "BH", "EH"]
ONSET_FRAC = 0.2
ONSET_MODE = "first"   # "first": first sample above the threshold (surfcat); "run": start of the run above it that holds
                       # the peak (an earlier, separate transient in a longer pre-event window cannot become the onset)


def snr(tr, q=0.99):
    env = np.abs(hilbert(np.nan_to_num(tr.data.astype(float))))
    med = np.median(env)
    return float(np.quantile(env, q) / med) if med > 1e-12 else np.nan


def envelopes(st0, start, coords):
    """coords: {(net, sta): (lat, lon, elev_m)}; stations missing from it are skipped."""
    st0 = st0.select(channel="??Z")
    st = Stream()
    for ns in sorted({(tr.stats.network, tr.stats.station) for tr in st0}):
        s = st0.select(network=ns[0], station=ns[1])
        band = next((b for b in PREF if s.select(channel=b + "Z")), None)
        s = s.select(channel=band + "Z").copy() if band else Stream()
        if len(s) != 1 or ns not in coords:
            continue
        tr = s[0]
        tr.trim(start - PRE, start + POST)
        if tr.stats.npts < 60 * tr.stats.sampling_rate:
            continue
        la, lo, el = coords[ns]
        tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el)
        st += tr
    if not len(st):
        return st, None
    f = st.copy()
    f.detrend("demean")
    f.taper(max_percentage=None, max_length=5)
    f.resample(FS_WF)
    f.filter("bandpass", freqmin=FREQMIN, freqmax=FREQMAX, corners=3, zerophase=True)
    f = Stream([tr for tr in f if np.isfinite(snr(tr)) and snr(tr) >= SNR_MIN])
    if len(f) < 3:
        return f, None
    e = f.copy()
    for tr in e:
        if tr.stats.npts % 2 == 1:
            tr.trim(tr.stats.starttime, tr.stats.endtime + 1.0 / tr.stats.sampling_rate, pad=True, fill_value=0)
        tr.data = envelope(tr.data)
        tr.resample(FS_ENV)
    e.filter("lowpass", freq=LOWPASS)
    e.trim(f[0].stats.starttime + DT, f[0].stats.endtime - DT)
    return f, e


def env_times(e, start):
    rows = []
    for tr in e:
        t = tr.times() + (tr.stats.starttime - start)
        y = tr.data.astype(float)
        noise = np.percentile(y, 10)
        k = int(np.argmax(y))
        above = np.flatnonzero(y[:k + 1] >= noise + ONSET_FRAC * (y[k] - noise))
        if ONSET_MODE == "run":
            below = np.flatnonzero(y[:k + 1] < noise + ONSET_FRAC * (y[k] - noise))
            above = np.array([below[-1] + 1 if len(below) else 0])
        wgt = np.clip(y - noise, 0, None)
        rows.append(dict(net=tr.stats.network, sta=tr.stats.station, t_env_onset=round(float(t[above[0]]), 2),
                         t_env_peak=round(float(t[k]), 2),
                         t_env_centroid=round(float(np.sum(t * wgt) / max(np.sum(wgt), 1e-20)), 2),
                         peak_over_noise=round(float(y[k] / max(noise, 1e-20)), 1)))
    return rows


def xcor(e):
    from enveloc.core import XCOR
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            loc = XCOR(e, plot=False, interact=False).locate()
        return float(loc.latitude), float(loc.longitude), float(getattr(loc, "depth", np.nan) or np.nan)
    except Exception:
        return None
