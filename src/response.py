"""Instrument response removal to ground velocity, shared by the retraining set builders and the detector.

Without it, EH (short-period) and BH/HH (broadband) traces carry different spectral shapes into the model,
and in training su sits mostly on EH (HH has 221 su vs 2,431 px), so the channel becomes a class cue.

Inventories: the local PNW StationXML copy first, then IRIS FDSN, then EIDA routing (European ESEC stations), cached on disk.
"""
import os, threading
import numpy as np, obspy
from scipy.fft import rfft, irfft, rfftfreq, next_fast_len
from obspy.signal.invsim import cosine_sac_taper

# Optional folder of StationXML files laid out as <NET>/<NET>.<STA>.xml (UW: the PNW StationXML copy). Unset = skip.
LOCAL_XML = os.environ.get("QXN_LOCAL_STATIONXML", "")
# Responses fetched from IRIS are cached here so each station is downloaded once.
CACHE = os.environ.get("QXN_STATIONXML_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "quakexnet", "stationxml"))
_INV = {}
_RESP = {}
_LOCK = threading.Lock()
NCOARSE = 2 ** 16          # evalresp grid; the response is smooth, so it is interpolated onto each trace's FFT grid


def get_inventory(net, sta):
    """Response-level inventory for one station, or None."""
    key = (net, sta)
    with _LOCK:
        if key in _INV:
            return _INV[key]
    inv = None
    for f in ([os.path.join(LOCAL_XML, net, f"{net}.{sta}.xml")] if LOCAL_XML else []) + [os.path.join(CACHE, f"{net}.{sta}.xml")]:
        if os.path.exists(f):
            try:
                inv = obspy.read_inventory(f)
                break
            except Exception:
                pass
    if inv is None:
        from obspy.clients.fdsn import Client, RoutingClient
        for make in [lambda: Client("IRIS", timeout=60), lambda: RoutingClient("eida-routing", timeout=60)]:
            try:
                inv = make().get_stations(network=net, station=sta, level="response")
                os.makedirs(CACHE, exist_ok=True)
                inv.write(os.path.join(CACHE, f"{net}.{sta}.xml"), format="STATIONXML")
                break
            except Exception:
                inv = None
    with _LOCK:
        _INV[key] = inv
    return inv


def _coarse(inv, tr):
    """(freqs, complex velocity response) on the coarse grid, cached per channel epoch and sampling rate."""
    resp = inv.get_response(tr.id, tr.stats.starttime)
    key = (tr.id, tr.stats.sampling_rate, id(resp))
    if key not in _RESP:
        R, f = resp.get_evalresp_response(1 / tr.stats.sampling_rate, NCOARSE, output="VEL")
        _RESP[key] = (f, R)
    return _RESP[key]


def to_velocity(st, inv=None):
    """Remove the response of every trace in place (output m/s). Traces without a usable response are dropped.
    pre_filt is a cosine taper 0.2-0.4 Hz and 0.40-0.45 x sampling rate, below the detector's 1-20 Hz band."""
    for tr in list(st):
        i = inv if inv is not None else get_inventory(tr.stats.network, tr.stats.station)
        sr = tr.stats.sampling_rate
        try:
            tr.detrend("demean")
            tr.taper(0.02, max_length=5)
            fc, Rc = _coarse(i, tr)
            n = len(tr.data)
            nfft = next_fast_len(n + int(60 * sr))
            f = rfftfreq(nfft, 1 / sr)
            R = np.interp(f, fc, Rc.real) + 1j * np.interp(f, fc, Rc.imag)
            w = cosine_sac_taper(f, (0.2, 0.4, 0.40 * sr, 0.45 * sr))
            ok = (w > 0) & (np.abs(R) > 0)
            X = rfft(tr.data.astype(np.float64), nfft)
            X[ok] *= w[ok] / R[ok]; X[~ok] = 0
            tr.data = irfft(X, nfft)[:n]
        except Exception:
            st.remove(tr)
    return st
