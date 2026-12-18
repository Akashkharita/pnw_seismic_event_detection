"""
Waveform fetching and cleaning for Mount Rainier surface (`su`) events.

Extracted from notebooks/su_clustering_new_new.ipynb so that the feature
extraction and cross-correlation stages can reuse it without importing torch
or seisbench. Behaviour is unchanged from the notebook except that the
QuakeXNet-specific constraints (3-component ENZ, >=100 s) are now optional:
physical feature extraction only needs a single vertical component.

pnwstore is used for years <= 2022, IRIS FDSN otherwise.
"""

import ast
import threading
import warnings

import numpy as np
import pandas as pd
from obspy import Stream, UTCDateTime
from obspy.clients.fdsn import Client as FDSNClient

warnings.filterwarnings('ignore')

# ── Mt Rainier bbox (used by the FDSN station resolver) ─────────────────────
MINLAT, MAXLAT = 46.65, 47.10
MINLON, MAXLON = -122.10, -121.55

# ── Window config ───────────────────────────────────────────────────────────
SECONDS_BEFORE    = 60.0     # context before nominal event start
SECONDS_AFTER     = 90.0     # context after
PNWSTORE_END_YEAR = 2022
TARGET_FS         = 100.0

EXCLUDED_CHANNELS = {'LHZ', 'VHZ', 'UHZ'}
REQUIRED_COMPONENTS = {'E', 'N', 'Z'}

try:
    from pnwstore.mseed import WaveformClient as PNWWaveformClient
    HAS_PNWSTORE = True
except ImportError:
    HAS_PNWSTORE = False

_meta_cache = {}      # (station, year) -> (net, sta, loc, chan) | None
_meta_lock = threading.Lock()
_thread_local = threading.local()


def is_excluded_channel(ch):
    return ch in EXCLUDED_CHANNELS


def get_pnw_client():
    if not HAS_PNWSTORE:
        return None
    if getattr(_thread_local, 'pnw_client', None) is None:
        _thread_local.pnw_client = PNWWaveformClient()
    return _thread_local.pnw_client


def get_fdsn_client():
    """One FDSN client per thread — the obspy client is not thread safe."""
    if getattr(_thread_local, 'fdsn_client', None) is None:
        _thread_local.fdsn_client = FDSNClient('IRIS')
    return _thread_local.fdsn_client


def resolve_net_loc_chan(fdsn_client, station, t_start, t_end,
                         loc_preference=('', '00', '01', '--')):
    """Cached FDSN lookup: station -> (net, sta, loc, chan)."""
    key = (station, t_start.year)
    with _meta_lock:
        if key in _meta_cache:
            return _meta_cache[key]
    try:
        inv = fdsn_client.get_stations(
            network='*', station=station, channel='*HZ',
            starttime=t_start, endtime=t_end,
            minlatitude=MINLAT, maxlatitude=MAXLAT,
            minlongitude=MINLON, maxlongitude=MAXLON,
            level='channel',
        )
    except Exception:
        with _meta_lock:
            _meta_cache[key] = None
        return None

    cands = []
    for net in inv:
        for sta in net:
            for cha in sta:
                if is_excluded_channel(cha.code):
                    continue
                cands.append((net.code, sta.code, cha.location_code or '', cha.code))
    if not cands:
        with _meta_lock:
            _meta_cache[key] = None
        return None

    rank = {l: i for i, l in enumerate(loc_preference)}
    cands.sort(key=lambda x: (rank.get(x[2], 999), x[3]))
    chosen = cands[0]
    with _meta_lock:
        _meta_cache[key] = chosen
    return chosen


def download_station_fdsn(fdsn_client, station, t_start, t_end):
    resolved = resolve_net_loc_chan(fdsn_client, station, t_start, t_end)
    if resolved is None:
        return Stream()
    net, sta, loc, chanZ = resolved
    chan_band = chanZ[:2]
    try:
        st = fdsn_client.get_waveforms(net, sta, loc, f'{chan_band}*', t_start, t_end)
        return st if st else Stream()
    except Exception:
        return Stream()


def download_station_pnwstore(station, t_start, t_end, preferred_chan=None):
    client = get_pnw_client()
    if client is None:
        return Stream()
    bands = []
    if preferred_chan:
        bands.append(preferred_chan[:2])
    for b in ('BH', 'HH', 'EH'):
        if b not in bands:
            bands.append(b)
    for band in bands:
        try:
            st = client.get_waveforms(
                starttime=t_start, endtime=t_end,
                station=station, channel=f'{band}*',
            )
            if st:
                return st
        except Exception:
            _thread_local.pnw_client = None
    return Stream()


def parse_stations(stations):
    """Catalog `stations` arrives as a list, ndarray, or its repr string."""
    if isinstance(stations, str):
        try:
            stations = ast.literal_eval(stations)
        except Exception:
            return []
    elif hasattr(stations, 'tolist'):
        stations = stations.tolist()
    return list(stations) if stations is not None else []


def download_event(row, fdsn_client=None,
                   seconds_before=SECONDS_BEFORE, seconds_after=SECONDS_AFTER):
    """Download every catalog station for one event row."""
    if fdsn_client is None:
        fdsn_client = get_fdsn_client()

    t0 = UTCDateTime(pd.Timestamp(row['rounded_start']).to_pydatetime())
    t_start = t0 - seconds_before
    t_end = t0 + seconds_after
    year = pd.Timestamp(row['rounded_start']).year

    stations = parse_stations(row['stations'])
    if not stations:
        return Stream()

    out = Stream()
    for sta in stations:
        try:
            if year <= PNWSTORE_END_YEAR and HAS_PNWSTORE:
                resolved = resolve_net_loc_chan(fdsn_client, sta, t_start, t_end)
                pref = resolved[3] if resolved else None
                st = download_station_pnwstore(sta, t_start, t_end, preferred_chan=pref)
                if not st:
                    st = download_station_fdsn(fdsn_client, sta, t_start, t_end)
            else:
                st = download_station_fdsn(fdsn_client, sta, t_start, t_end)
            if st:
                out += st
        except Exception:
            continue
    return out


def clean_stream(st, require_3c=False, min_seconds=60.0, verbose=False):
    """
    Dedup location codes, resample to 100 Hz, merge gaps with zeros, then drop
    stations that are too short (or, with require_3c, lack a full ENZ set).

    The notebook's embedding path needs require_3c=True and min_seconds=100
    because QuakeXNet demands it. Physical feature extraction runs on the
    vertical alone, so it uses the defaults and keeps far more stations.
    """
    if not st:
        if verbose:
            print('  clean_stream: empty input')
        return None
    st = st.copy()

    loc_pref = ['', '00', '01', '--']
    seen = {}
    for tr in st:
        k = (tr.stats.station, tr.stats.channel)
        if k not in seen:
            seen[k] = tr.stats.location
        else:
            cur_r = loc_pref.index(seen[k]) if seen[k] in loc_pref else 999
            new_r = loc_pref.index(tr.stats.location) if tr.stats.location in loc_pref else 999
            if new_r < cur_r:
                seen[k] = tr.stats.location
    st = Stream([tr for tr in st
                 if tr.stats.location == seen.get((tr.stats.station, tr.stats.channel),
                                                  tr.stats.location)])

    st = Stream([tr for tr in st if not is_excluded_channel(tr.stats.channel)])

    for tr in st:
        if tr.stats.sampling_rate != TARGET_FS:
            try:
                tr.resample(TARGET_FS)
            except Exception:
                pass

    st.sort()
    try:
        st.merge(method=1, fill_value=0, interpolation_samples=0)
    except Exception:
        if verbose:
            print('  clean_stream: merge failed')
        return None

    by_station = {}
    for tr in st:
        by_station.setdefault(tr.stats.station, []).append(tr)

    keep = []
    for sta, traces in by_station.items():
        if require_3c:
            comps = {tr.stats.channel[-1] for tr in traces}
            if not REQUIRED_COMPONENTS.issubset(comps):
                if verbose:
                    print(f'  drop {sta}: missing components, has {sorted(comps)}')
                continue
        durations = [tr.stats.npts / tr.stats.sampling_rate for tr in traces]
        if min(durations) < min_seconds:
            if verbose:
                print(f'  drop {sta}: shortest comp {min(durations):.1f}s < {min_seconds}s')
            continue
        keep.extend(traces)

    if not keep:
        if verbose:
            print('  clean_stream: no station passed validation')
        return None
    return Stream(keep)


def compute_snr(tr, peak_time, signal_window=20.0, noise_window=20.0,
                signal_offset=-5.0, noise_offset=-30.0):
    """SNR in dB from RMS ratio of a signal window to a pre-event noise window."""
    sig = tr.copy().trim(starttime=peak_time + signal_offset,
                         endtime=peak_time + signal_offset + signal_window).data
    noise = tr.copy().trim(starttime=peak_time + noise_offset,
                           endtime=peak_time + noise_offset + noise_window).data
    if len(sig) < 10 or len(noise) < 10:
        return None
    sig_rms = np.sqrt(np.mean(sig.astype(np.float64) ** 2))
    noise_rms = np.sqrt(np.mean(noise.astype(np.float64) ** 2))
    if noise_rms < 1e-12:
        return None
    return float(20.0 * np.log10(sig_rms / noise_rms))
