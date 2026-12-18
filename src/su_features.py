"""
Physical waveform features for Mount Rainier surface (`su`) events.

Motivation
----------
The QuakeXNet 128-d embedding is degenerate within the single `su` class
(participation ratio 3.66/128; PC2 correlates rho=0.70 with the classifier's
own peak_prob). A classifier trained to separate eq/su/px/noise has no reason
to preserve within-`su` source character, so it does not.

This module replaces it with features that are measured directly off the
waveform and that have physical names — the axes Allstadt & Malone (2014)
discriminate Rainier surface events on: how long the event shakes, how
abruptly it starts, how the energy decays, and where it sits in frequency.

Everything here runs on a single vertical component, so it does not inherit
QuakeXNet's 3-component / 100-second requirement. No location information is
used anywhere in this module.

Feature groups
--------------
envelope  : duration, rise time, decay, envelope shape, impulsiveness
spectral  : peak/centroid/bandwidth/rolloff, frequency index, band ratios
tfreq     : how the spectral centroid drifts through the event

References
----------
Allstadt, K., & Malone, S. D. (2014). Swarms of repeating stick-slip icequakes
triggered by snow loading at Mount Rainier. JGR Earth Surface, 119, 1180-1203.
"""

import numpy as np
from scipy.signal import hilbert, spectrogram, welch
from scipy.stats import kurtosis, skew

# Analysis band. Rainier surface events live roughly 1-20 Hz; below 1 Hz is
# microseism and above 20 Hz is mostly site/instrument noise.
FREQ_MIN = 1.0
FREQ_MAX = 20.0

# Frequency index bands, following the volcano-seismology convention of a
# log ratio between an upper and a lower band.
FI_LOW_BAND = (1.0, 5.0)
FI_HIGH_BAND = (5.0, 15.0)

# Band-energy ratio edges.
ENERGY_BANDS = [(1, 3), (3, 6), (6, 10), (10, 20)]

ENV_SMOOTH_SEC = 0.5      # envelope smoothing window
ONSET_FRAC = 0.2          # onset = last crossing of this fraction of peak before peak
NOISE_FACTOR = 2.0        # duration threshold is this multiple of the noise floor

FEATURE_NAMES = [
    # envelope
    'duration_s', 'rise_time_s', 'decay_time_s', 'rise_ratio',
    'env_kurtosis', 'env_skew', 'crest_factor', 'onset_sharpness',
    'coda_decay_rate', 'env_rms_ratio',
    # spectral
    'peak_freq_hz', 'spec_centroid_hz', 'spec_bandwidth_hz',
    'spec_rolloff85_hz', 'freq_index', 'spec_flatness',
    'band_ratio_1_3', 'band_ratio_3_6', 'band_ratio_6_10', 'band_ratio_10_20',
    # time-frequency
    'centroid_drift_hz', 'centroid_ratio_late_early',
]


def _smooth(x, n):
    """Moving average with edge padding, n in samples."""
    if n < 2:
        return x
    k = np.ones(int(n)) / float(int(n))
    return np.convolve(np.pad(x, (int(n) // 2, int(n) // 2), mode='edge'), k,
                       mode='same')[int(n) // 2: int(n) // 2 + len(x)]


def compute_envelope(data, fs, smooth_sec=ENV_SMOOTH_SEC):
    """Smoothed analytic-signal envelope."""
    env = np.abs(hilbert(data))
    return _smooth(env, max(1, int(round(smooth_sec * fs))))


def envelope_features(data, fs, noise_level=None):
    """
    Time-domain shape. This is the group that separates a short impulsive
    icequake from a long emergent rockfall or debris flow.

    `noise_level` is the pre-event envelope floor. Duration is the contiguous
    run around the peak that stays above it — a cumulative-energy definition
    would instead integrate the pre- and post-event noise and report the whole
    analysis window for every event.
    """
    out = {k: np.nan for k in FEATURE_NAMES[:10]}
    env = compute_envelope(data, fs)
    if env.size < int(fs) or not np.isfinite(env).all():
        return out
    peak_val = env.max()
    if peak_val <= 0:
        return out
    ipeak = int(np.argmax(env))

    if noise_level is None or not np.isfinite(noise_level) or noise_level <= 0:
        noise_level = np.median(env)

    # Duration: contiguous excursion around the peak above the noise floor,
    # floored at ONSET_FRAC of peak so a high-SNR event is not over-measured.
    dur_thresh = max(NOISE_FACTOR * noise_level, 0.1 * peak_val)
    below_pre = np.where(env[:ipeak + 1] < dur_thresh)[0]
    i_dur_lo = int(below_pre[-1]) if below_pre.size else 0
    below_post = np.where(env[ipeak:] < dur_thresh)[0]
    i_dur_hi = ipeak + int(below_post[0]) if below_post.size else len(env) - 1
    duration = max((i_dur_hi - i_dur_lo) / fs, 1.0 / fs)

    # Onset: last time before the peak that the envelope was below ONSET_FRAC
    # of peak. Emergent events give a long rise, impulsive ones a short one.
    thresh = max(ONSET_FRAC * peak_val, NOISE_FACTOR * noise_level)
    below = np.where(env[:ipeak + 1] < thresh)[0]
    i_onset = int(below[-1]) if below.size else 0
    rise_time = max((ipeak - i_onset) / fs, 1.0 / fs)

    after = np.where(env[ipeak:] < thresh)[0]
    i_end = ipeak + int(after[0]) if after.size else len(env) - 1
    decay_time = max((i_end - ipeak) / fs, 1.0 / fs)

    out['duration_s'] = float(duration)
    out['rise_time_s'] = float(rise_time)
    out['decay_time_s'] = float(decay_time)
    out['rise_ratio'] = float(rise_time / (rise_time + decay_time))

    # Shape statistics are measured on the event itself, not on the padded
    # analysis window, otherwise they mostly describe the pre-event noise.
    ev_env = env[i_dur_lo:i_dur_hi + 1]
    ev_data = data[i_dur_lo:i_dur_hi + 1]
    if ev_env.size < 3:
        ev_env, ev_data = env, data
    out['env_kurtosis'] = float(kurtosis(ev_env))
    out['env_skew'] = float(skew(ev_env))

    rms = np.sqrt(np.mean(ev_data.astype(np.float64) ** 2))
    out['crest_factor'] = float(np.max(np.abs(ev_data)) / rms) if rms > 0 else np.nan

    # Onset sharpness: steepest rise of the log envelope, normalised by the
    # peak. Large for a sharp snap, small for a slow build-up.
    seg = env[i_onset:ipeak + 1]
    if seg.size > 2:
        d = np.diff(np.log(np.maximum(seg, peak_val * 1e-6))) * fs
        out['onset_sharpness'] = float(np.nanmax(d))

    # Coda decay: slope of log envelope after the peak (1/s, negative).
    coda = env[ipeak:i_end + 1]
    if coda.size > int(fs):
        t = np.arange(coda.size) / fs
        y = np.log(np.maximum(coda, peak_val * 1e-6))
        good = np.isfinite(y)
        if good.sum() > 2:
            out['coda_decay_rate'] = float(np.polyfit(t[good], y[good], 1)[0])

    # Mean-to-peak envelope ratio: cigar-shaped (sustained) vs spiky.
    out['env_rms_ratio'] = float(ev_env.mean() / peak_val)
    return out


def spectral_features(data, fs):
    """Where the energy sits in frequency, measured on the Welch PSD."""
    out = {k: np.nan for k in FEATURE_NAMES[10:20]}
    nper = int(min(len(data), max(256, fs * 4)))
    if len(data) < nper:
        return out
    f, p = welch(data, fs=fs, nperseg=nper)
    band = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    f, p = f[band], p[band]
    if p.sum() <= 0 or f.size < 4:
        return out

    pn = p / p.sum()
    centroid = float(np.sum(f * pn))
    out['peak_freq_hz'] = float(f[int(np.argmax(p))])
    out['spec_centroid_hz'] = centroid
    out['spec_bandwidth_hz'] = float(np.sqrt(np.sum(((f - centroid) ** 2) * pn)))
    out['spec_rolloff85_hz'] = float(f[int(np.searchsorted(np.cumsum(pn), 0.85))])

    # Frequency index: log10 ratio of upper-band to lower-band mean amplitude.
    lo = (f >= FI_LOW_BAND[0]) & (f < FI_LOW_BAND[1])
    hi = (f >= FI_HIGH_BAND[0]) & (f < FI_HIGH_BAND[1])
    if lo.any() and hi.any():
        a_lo, a_hi = np.sqrt(p[lo]).mean(), np.sqrt(p[hi]).mean()
        if a_lo > 0 and a_hi > 0:
            out['freq_index'] = float(np.log10(a_hi / a_lo))

    # Spectral flatness (Wiener entropy): ~0 tonal/harmonic, ~1 broadband.
    pos = p[p > 0]
    if pos.size > 1:
        out['spec_flatness'] = float(np.exp(np.mean(np.log(pos))) / np.mean(pos))

    for (a, b) in ENERGY_BANDS:
        m = (f >= a) & (f < b)
        out[f'band_ratio_{a}_{b}'] = float(p[m].sum() / p.sum()) if m.any() else np.nan
    return out


def timefreq_features(data, fs):
    """
    Does the event get lower-frequency as it goes? Debris flows and large
    rockfalls drift downward as the source coarsens; a stick-slip icequake
    does not drift at all.
    """
    out = {k: np.nan for k in FEATURE_NAMES[20:]}
    nper = int(min(len(data) // 4, max(128, fs * 2)))
    if nper < 32 or len(data) < nper * 4:
        return out
    f, t, S = spectrogram(data, fs=fs, nperseg=nper, noverlap=nper // 2)
    band = (f >= FREQ_MIN) & (f <= FREQ_MAX)
    f, S = f[band], S[band]
    colsum = S.sum(axis=0)
    good = colsum > 0
    if good.sum() < 4:
        return out
    cent = (f[:, None] * S).sum(axis=0)[good] / colsum[good]
    tg = t[good]

    out['centroid_drift_hz'] = float(np.polyfit(tg, cent, 1)[0] * (tg[-1] - tg[0]))
    half = len(cent) // 2
    early, late = cent[:half].mean(), cent[half:].mean()
    if early > 0:
        out['centroid_ratio_late_early'] = float(late / early)
    return out


def event_window(data, fs, noise_level):
    """
    Index bounds of the contiguous above-noise excursion containing the peak,
    padded by one second either side. Spectral features are measured here
    rather than on the full analysis window so that the pre-event noise does
    not dilute them.
    """
    env = compute_envelope(data, fs)
    peak_val = env.max()
    if peak_val <= 0:
        return 0, len(data) - 1
    ipeak = int(np.argmax(env))
    thresh = max(NOISE_FACTOR * noise_level, 0.1 * peak_val)
    pre = np.where(env[:ipeak + 1] < thresh)[0]
    post = np.where(env[ipeak:] < thresh)[0]
    i_lo = int(pre[-1]) if pre.size else 0
    i_hi = ipeak + int(post[0]) if post.size else len(env) - 1
    pad = int(fs)
    return max(0, i_lo - pad), min(len(data) - 1, i_hi + pad)


def extract_features(tr, fmin=FREQ_MIN, fmax=FREQ_MAX, pre_seconds=20.0):
    """
    All features for one already-trimmed obspy Trace.

    `pre_seconds` is how much pre-event lead-in the trace carries; the noise
    floor is measured there and used to bound the event in time. Returns a
    dict keyed by FEATURE_NAMES, with NaN where a feature could not be
    measured.
    """
    tr = tr.copy()
    try:
        tr.detrend('demean')
        tr.detrend('linear')
        tr.taper(0.05)
        tr.filter('bandpass', freqmin=fmin, freqmax=fmax, corners=4, zerophase=True)
    except Exception:
        return {k: np.nan for k in FEATURE_NAMES}

    data = tr.data.astype(np.float64)
    fs = float(tr.stats.sampling_rate)
    if data.size < int(fs) or not np.isfinite(data).all() or np.allclose(data, 0):
        return {k: np.nan for k in FEATURE_NAMES}

    # Noise floor from the pre-event lead-in, stopping short of the nominal
    # onset so an early-arriving event does not contaminate the estimate.
    env = compute_envelope(data, fs)
    n_pre = int(max(0.0, pre_seconds - 5.0) * fs)
    noise_level = float(np.median(env[:n_pre])) if n_pre > int(fs) else float(np.median(env))

    i_lo, i_hi = event_window(data, fs, noise_level)
    ev = data[i_lo:i_hi + 1]
    if ev.size < int(fs):
        ev = data

    feats = {}
    feats.update(envelope_features(data, fs, noise_level=noise_level))
    feats.update(spectral_features(ev, fs))
    feats.update(timefreq_features(ev, fs))
    return feats


RMS_WIN_SEC = 5.0         # sliding window for the RMS profile
RMS_STEP_SEC = 1.0
NOISE_PCTL = 20.0         # noise level = this percentile of the RMS profile
ONSET_CROSS = 2.0         # onset = where RMS rises through this x noise
SNR_MIN_DB = 6.0          # reject the event below this measured SNR


def rms_profile(data, fs, win_sec=RMS_WIN_SEC, step_sec=RMS_STEP_SEC):
    """Sliding-window RMS and the window start times, in seconds."""
    n = int(win_sec * fs)
    step = max(1, int(step_sec * fs))
    if len(data) < n * 2:
        return np.array([]), np.array([])
    starts = np.arange(0, len(data) - n, step)
    # Cumulative sum of squares makes this O(n) rather than O(n * win).
    cs = np.concatenate([[0.0], np.cumsum(data.astype(np.float64) ** 2)])
    ms = (cs[starts + n] - cs[starts]) / n
    return np.sqrt(np.maximum(ms, 0.0)), starts / fs


def detect_onset(tr, t0, search_before=40.0, search_after=70.0):
    """
    Locate the event on one trace and measure its SNR.

    Returns (onset_UTCDateTime, snr_db) or (None, -inf).

    The catalog `rounded_start` is only a coarse cluster time — the energy
    typically arrives ~40 s later — so the event has to be found, not assumed.

    Both the noise level and the signal level come from the same sliding-RMS
    profile, with noise taken as a low percentile of it rather than from a
    fixed pre-event window. That matters here: Rainier surface events can run
    for tens of seconds, so a fixed "30 s before the pick" noise window often
    lands *inside* the event and reports an SNR near zero (or negative) for a
    perfectly good signal. A percentile of the whole profile cannot be
    captured that way unless the event fills most of the record.
    """
    w = tr.copy()
    try:
        w.detrend('demean')
        w.filter('bandpass', freqmin=FREQ_MIN, freqmax=FREQ_MAX,
                 corners=4, zerophase=True)
        w.trim(t0 - search_before, t0 + search_after)
    except Exception:
        return None, -np.inf

    fs = float(w.stats.sampling_rate)
    data = w.data.astype(np.float64)
    if data.size < int(fs * 20) or not np.isfinite(data).all():
        return None, -np.inf

    rms, tsec = rms_profile(data, fs)
    if rms.size < 5:
        return None, -np.inf

    noise = float(np.percentile(rms, NOISE_PCTL))
    peak = float(rms.max())
    if noise <= 1e-12 or peak <= 0:
        return None, -np.inf
    snr_db = float(20.0 * np.log10(peak / noise))

    # Onset: walk back from the peak to where the profile last sat at the
    # noise floor. That is the start of the event, not the middle of it.
    ipk = int(np.argmax(rms))
    below = np.where(rms[:ipk + 1] < ONSET_CROSS * noise)[0]
    ionset = int(below[-1]) if below.size else 0
    return w.stats.starttime + float(tsec[ionset]), snr_db


NETWORK_TOL_SEC = 15.0    # stations must agree on the onset to within this
MIN_AGREEING = 2          # ...and at least this many must agree


def pick_reference_trace(st, t0, pre=20.0, post=60.0, snr_min=SNR_MIN_DB,
                         tol=NETWORK_TOL_SEC, min_agreeing=MIN_AGREEING):
    """
    Choose the station and time window to measure on, requiring the network to
    agree that an event happened.

    Per-station SNR alone is not a usable gate. The SNR here is a peak-to-
    percentile ratio of the RMS profile, and almost any seismic record has
    enough natural amplitude variation to clear a few dB of it — measured on
    real data, 100% of catalog rows passed, which means the threshold was
    sorting nothing. What actually separates an event from a noise excursion
    is that an event is seen at the *same time* everywhere: the network is
    only ~20 km across and surface waves run 1-2 km/s, so real onsets agree
    within ~15 s while independent noise picks scatter over the whole search
    window (observed spreads up to 87 s).

    So: detect on every vertical, then find the largest group of onsets that
    fall within `tol` of each other. The event is accepted only if at least
    `min_agreeing` stations are in that group. The reference trace is the
    highest-SNR member of it, which also stops a loud noise burst at one
    station from being chosen over the real signal.

    Returns (trimmed_trace, station, snr_db, onset, diag). `diag` always
    carries the counts the gate acted on — how many verticals were available,
    how many agreed, and their spread — so the detectability bias the gate
    introduces can be measured afterwards instead of guessed at. On rejection
    the first four are None and diag still describes what was seen.
    """
    diag = {'n_vertical': 0, 'n_cand': 0, 'n_agree': 0, 'onset_spread_s': np.nan}
    verts = st.select(channel='*Z')
    diag['n_vertical'] = len(verts)
    cands = []
    for tr in verts:
        try:
            onset, snr = detect_onset(tr, t0)
            if onset is not None and np.isfinite(snr) and snr >= snr_min:
                cands.append((onset, float(snr), tr))
        except Exception:
            continue
    diag['n_cand'] = len(cands)
    if not cands:
        return None, None, None, None, diag

    # Largest group of mutually-consistent onsets. O(n^2) over a handful of
    # stations, so a sweep is not worth the complexity.
    times = np.array([float(c[0] - t0) for c in cands])
    best_group, best_key = None, (-1, -np.inf)
    for i in range(len(cands)):
        grp = [j for j in range(len(cands)) if abs(times[j] - times[i]) <= tol]
        key = (len(grp), max(cands[j][1] for j in grp))
        if key > best_key:
            best_key, best_group = key, grp

    if best_group is not None:
        diag['n_agree'] = len(best_group)
        diag['onset_spread_s'] = float(np.ptp(times[best_group])) if len(best_group) > 1 else 0.0
    if best_group is None or len(best_group) < min_agreeing:
        return None, None, None, None, diag

    # Reference = highest SNR among the agreeing stations.
    j = max(best_group, key=lambda k: cands[k][1])
    onset, snr, tr = cands[j]

    cut = tr.copy().trim(onset - pre, onset + post, pad=True, fill_value=0)
    if cut.stats.npts < int(cut.stats.sampling_rate):
        return None, None, None, None, diag
    return cut, tr.stats.station, float(snr), onset, diag
