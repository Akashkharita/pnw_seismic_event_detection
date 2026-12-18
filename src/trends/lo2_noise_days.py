"""Daily 1-2 Hz background noise at UW.LO2 (and UW.RCS), to mark the days on which v13 labelling at LO2 is degraded
(C44: in high 1-2 Hz noise v13 calls LO2 su px). Every day 2010-25 of the station's EHZ (pnwstore up to 2022, the
IRIS day cache after): Welch PSD (counts^2/Hz; the response has not changed since 2009) in 144 ten-minute windows;
per window the median power in 1-2, 2-5 and 5-10 Hz (dB). Per day: the 20th percentile over the windows (the quiet
background, little affected by events) and the median.

  ~/miniconda3/envs/surface/bin/python src/trends/lo2_noise_days.py          (resumable: skips days already done)
Out: /data/wsd01/ak287/trends/noise_days.csv  (station, day, n_win, p20_1-2, med_1-2, p20_2-5, ...)
"""
import os, sys, io
from multiprocessing import Pool
import numpy as np, pandas as pd

OUT = "/data/wsd01/ak287/trends/noise_days.csv"
IRIS = "/data/wsd01/ak287/iris_cache"
STA = ["UW.LO2", "UW.RCS"]
BANDS = [(1, 2), (2, 5), (5, 10)]


def read(ns, day):
    import obspy
    net, sta = ns.split(".")
    if day.year <= 2022:
        from pnwstore import WaveformClient
        st = WaveformClient().get_waveforms(network=net, station=sta, channel="EHZ", year=day.year, doy=day.dayofyear)
    else:
        f = os.path.join(IRIS, ns, f"{day:%Y-%m-%d}.mseed")
        st = obspy.read(f).select(channel="EHZ") if os.path.exists(f) else obspy.Stream()
    return st


def one(args):
    import scipy.signal as ss
    ns, day = args
    try:
        st = read(ns, day)
        st.merge(fill_value=None)
    except Exception:
        return None
    rows = []
    for tr in st.split():
        fs = tr.stats.sampling_rate
        x = tr.data.astype(np.float64)
        n = int(600 * fs)
        for i in range(0, len(x) - n + 1, n):
            w = x[i:i + n]
            f, P = ss.welch(w - w.mean(), fs=fs, nperseg=int(20 * fs))
            rows.append([10 * np.log10(np.median(P[(f >= a) & (f < b)]) + 1e-30) for a, b in BANDS])
    if not rows:
        return None
    R = np.array(rows)
    d = dict(station=ns, day=f"{day:%Y-%m-%d}", n_win=len(R))
    for k, (a, b) in enumerate(BANDS):
        d[f"p20_{a}-{b}"] = round(float(np.percentile(R[:, k], 20)), 2)
        d[f"med_{a}-{b}"] = round(float(np.median(R[:, k])), 2)
    return d


def main():
    days = pd.date_range("2010-01-01", "2025-12-31")
    done = set()
    if os.path.exists(OUT):
        D = pd.read_csv(OUT); done = set(zip(D.station, D.day))
    jobs = [(ns, d) for ns in STA for d in days if (ns, f"{d:%Y-%m-%d}") not in done]
    print(len(jobs), "station-days to do", flush=True)
    with Pool(16) as p:
        buf = []
        for k, r in enumerate(p.imap_unordered(one, jobs, chunksize=4)):
            if r is not None:
                buf.append(r)
            if len(buf) >= 200 or (k == len(jobs) - 1 and buf):
                pd.DataFrame(buf).to_csv(OUT, mode="a", header=not os.path.exists(OUT), index=False); buf = []
            if k % 500 == 0:
                print(k, "/", len(jobs), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
