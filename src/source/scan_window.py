"""Scan continuous data for the largest network-wide emergent events in a time window (8 Dec 2026).

Used for date-only avalanche reports (NWAC 17 Apr 2026 D4.5 'Rainier north side', seen from Crystal), where the catalog
(2010-2025) does not reach. Per station (the 16 catalog v3 stations, vertical): 2-8 Hz band, 1-s mean envelope,
noise = running 1-h median; network trigger = seconds where >= N_MIN stations exceed 4 x noise (12 dB), joined when
gaps <= 10 s. Per event: start, end, duration, number of stations, per-station peak SNR and peak time, network size
= median of the 5 largest station log10 peak amplitudes (counts, not calibrated); ranked by snr5_db = 5th largest station
peak SNR (robust to a single glitching station); dur6_s = seconds with >= N_MIN stations above 6 dB.
  ~/miniconda3/envs/surface/bin/python src/source/scan_window.py fetch|detect START END TAG
Out: W/audit/nwac/scan_<TAG>/{env_<sta>.npy, events.csv}
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain")); sys.path.insert(0, os.path.join(HERE, ".."))
W = "/data/wsd01/ak287/source/epoch"
STA = "UW.STAR,UW.RCM,UW.RCS,CC.OBSR,UW.RER,CC.PANH,UW.LON,UW.FMW,CC.MILD,CC.PARA,CC.COPP,CC.PR05,CC.RUSH,CC.PR04,CC.OPCH,CC.LONR".split(",")
N_MIN, THR, CHUNK_H = 5, 4.0, 6


def _env(tr):
    from scipy.signal import butter, sosfiltfilt, hilbert
    fs = tr.stats.sampling_rate; z = tr.data.astype(float); z -= z.mean()
    y = sosfiltfilt(butter(4, [2.0, 8.0], btype="band", fs=fs, output="sos"), z)
    n = int(fs); e = np.abs(hilbert(y)); m = len(e) // n
    return e[: m * n].reshape(m, n).mean(1)


def fetch(a, b, O):
    from obspy import UTCDateTime
    import threading, relabel_stream
    from other_volcanoes import raw_station
    relabel_stream.IRIS_LOCK = threading.Lock()                # iris_get expects the lock a worker pool normally sets
    a, b = UTCDateTime(a), UTCDateTime(b); N = int(b - a)
    for ns in STA:
        p = f"{O}/env_{ns}.npy"
        if os.path.exists(p):
            continue
        out = np.full(N, np.nan); t = a
        while t < b:
            u = min(b, t + CHUNK_H * 3600)
            try:
                st = raw_station(ns, t - 60, u + 60)
                z = [tr for tr in st if tr.stats.channel.endswith("Z") and tr.stats.channel[:2] in ("HH", "BH", "EH")]
                z.sort(key=lambda tr: {"HH": 0, "BH": 1, "EH": 2}[tr.stats.channel[:2]])
                if z:
                    band = z[0].stats.channel[:2]; zz = st.select(channel=band + "Z").merge(fill_value=0)[0]
                    zz.trim(t, u, pad=True, fill_value=0); e = _env(zz); i0 = int(t - a)
                    out[i0: i0 + len(e)] = e[: N - i0]
            except Exception as ex:
                print("fail", ns, t, repr(ex)[:100], flush=True)
            t = u
        np.save(p, out); print(ns, "ok", int(np.isfinite(out).sum()), "s", flush=True)


def detect(a, O, skip=("UW.STAR",)):
    """STAR is skipped: its boxcar glitches give 80-90 dB spikes (seen 8 Dec on the 17 Apr 2026 scan)."""
    a = pd.Timestamp(a, tz="UTC"); E = {}
    for ns in [s for s in STA if s not in skip]:
        p = f"{O}/env_{ns}.npy"
        if os.path.exists(p):
            e = np.load(p); e[e <= 0] = np.nan
            if np.isfinite(e).sum() > 3600:
                E[ns] = e
    names = list(E); X = np.vstack([E[k] for k in names])
    noise = np.vstack([pd.Series(x).rolling(3600, center=True, min_periods=600).median().values for x in X])
    R = X / noise; hit = (R >= THR).sum(0) >= N_MIN
    idx = np.where(hit)[0]; ev = []
    if len(idx):
        groups = np.split(idx, np.where(np.diff(idx) > 10)[0] + 1)
        for g in groups:
            s0, s1 = int(g[0]), int(g[-1]); w = slice(max(0, s0 - 30), min(X.shape[1], s1 + 60))
            pk = np.nanmax(R[:, w], axis=1); pt = np.nanargmax(np.nan_to_num(R[:, w], nan=-1), axis=1) + w.start
            amp = np.nanmax(X[:, w], axis=1); good = pk >= THR
            above = (R[:, w] >= 2.0).sum(0) >= N_MIN                                    # >= 6 dB on >= N_MIN stations
            ev.append(dict(t_start=a + pd.Timedelta(seconds=s0), dur_trig_s=s1 - s0 + 1, n_sta=int(good.sum()),
                           snr5_db=float(20 * np.log10(np.sort(pk[np.isfinite(pk)])[-5])), dur6_s=int(above.sum()),
                           size=float(np.median(np.sort(np.log10(amp[good]))[-5:])) if good.sum() else np.nan,
                           snr_max_db=float(20 * np.log10(np.nanmax(pk))), top_sta=names[int(np.nanargmax(pk))],
                           peaks={names[i]: [round(float(20 * np.log10(pk[i])), 1), int(pt[i] - s0)] for i in np.where(good)[0]}))
    D = pd.DataFrame(ev)
    if len(D):
        D["t_pdt"] = D.t_start.dt.tz_convert("America/Los_Angeles"); D = D.sort_values("snr5_db", ascending=False)
    D.to_csv(f"{O}/events.csv", index=False); print(len(names), "stations;", len(D), "network events")
    pd.set_option("display.width", 250)
    print(D.head(25)[["t_start", "t_pdt", "dur_trig_s", "dur6_s", "n_sta", "snr5_db", "snr_max_db", "top_sta"]].to_string())


def long(a, O, skip=("UW.STAR", "UW.RCS", "CC.OPCH")):
    """Long-duration events (a large avalanche lasts minutes): network level = median over stations of the envelope in dB
    above the running 1-h median, smoothed by a 30-s running median (one glitching station cannot carry it); events =
    runs >= 6 dB lasting >= 60 s (gaps <= 20 s joined). RCS and OPCH are flat (no signal) on 16-17 Apr 2026."""
    a = pd.Timestamp(a, tz="UTC"); E = {}
    for ns in [s for s in STA if s not in skip]:
        p = f"{O}/env_{ns}.npy"
        if os.path.exists(p):
            e = np.load(p); e[e <= 0] = np.nan
            if np.isfinite(e).sum() > 3600:
                E[ns] = e
    X = np.vstack(list(E.values())); noise = np.vstack([pd.Series(x).rolling(3600, center=True, min_periods=600).median().values for x in X])
    dB = 20 * np.log10(X / noise); net = pd.Series(np.nanmedian(dB, axis=0)).rolling(30, center=True, min_periods=10).median().values
    idx = np.where(net >= 6)[0]; ev = []
    if len(idx):
        for g in np.split(idx, np.where(np.diff(idx) > 20)[0] + 1):
            if g[-1] - g[0] + 1 >= 60:
                w = slice(g[0], g[-1] + 1); pk = np.nanmax(dB[:, w], axis=1)
                ev.append(dict(t_start=a + pd.Timedelta(seconds=int(g[0])), dur_s=int(g[-1] - g[0] + 1), net_peak_db=float(np.nanmax(net[w])),
                               net_mean_db=float(np.nanmean(net[w])), top3=", ".join(f"{k.split('.')[1]} {v:.0f}" for k, v in sorted(zip(E, pk), key=lambda x: -np.nan_to_num(x[1]))[:3])))
    D = pd.DataFrame(ev)
    if len(D):
        D["t_pdt"] = D.t_start.dt.tz_convert("America/Los_Angeles"); D = D.sort_values("dur_s", ascending=False)
    D.to_csv(f"{O}/long_events.csv", index=False); pd.set_option("display.width", 250); print(len(E), "stations;", len(D), "long events"); print(D.head(25).to_string())


if __name__ == "__main__":
    mode, a, b, tag = sys.argv[1:5]; O = f"{W}/audit/nwac/scan_{tag}"; os.makedirs(O, exist_ok=True)
    {"fetch": lambda: fetch(a, b, O), "detect": lambda: detect(a, O), "long": lambda: long(a, O)}[mode]()
