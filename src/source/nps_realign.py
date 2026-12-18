"""Re-centre the windows of the NPS geologic-event references on their seismic onset (nps_check.py, 30 Nov 2026).

The mora_check.py windows start at the largest catalog event within tol_min of the reported time. nps_check.py showed
that for several avalanches the signal starts before that catalog onset (mora42a/42c by ~35-65 s) or before the window
(mora169: the shaking is over by the window onset), so the peak, rise time and noise level were measured wrongly.

  wide    fetch t_rep - 7 min .. t_rep + 5 min (same stations as mora_check: up to 8 within 25 km) -> W/mora_wide_multi
  onset   per event: 2-8 Hz 2-s RMS envelope at each station within ONSET_KM of the reported place, divided by its
          noise (20th percentile of the window); network stack = median over stations of log10(env / noise). The
          event = the highest stack peak within tol_min + SEARCH_PAD_S of the reported time; onset = walking back from
          that peak until the stack stays below log10(2) for 5 s. Clear = peak stack >= log10(CLEAR_SNR) with >= 3 stations.
          -> W/mora/windows_v2.csv (t0 = onset; clear, peak_snr, shift_s vs the old window)
  fetch   the standard 12-min window (onset - 120 s .. onset + 600 s) for the clear events -> W/mora_v2_multi (the folder
          name must end in "multi": feasibility.fetch_one picks the window length and station count from it)
  ~/miniconda3/envs/surface/bin/python src/source/nps_realign.py wide|onset|fetch
"""
import os, sys, argparse
import numpy as np, pandas as pd
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import feasibility as F                                        # noqa: E402
import apply as A                                              # noqa: E402

D = os.path.join(F.W, "mora")
ONSET_KM, SEARCH_PAD_S, CLEAR_SNR = 15.0, 180.0, 5.0
WIDE_PRE_MIN = 5.0          # wide window t0 = t_rep - 5 min, so it spans t_rep - 7 .. t_rep + 5 min
DROP = {"mora136", "mora137", "mora42b"}


def km(lat1, lon1, lat2, lon2):
    return np.hypot((np.asarray(lon1) - lon2) * 111.32 * np.cos(np.radians(46.85)), (np.asarray(lat1) - lat2) * 110.57)


def events():
    W = pd.read_csv(os.path.join(D, "windows.csv")).merge(pd.read_csv(os.path.join(D, "events_timed.csv"))[["id", "tol_min"]], on="id")
    return W[~W.id.isin(DROP)].reset_index(drop=True)


def wide():
    W = events().copy()
    W["t0"] = pd.to_datetime(W.t_rep) - pd.Timedelta(minutes=WIDE_PRE_MIN); W["t1"] = W.t0
    W.to_csv(os.path.join(D, "wide.csv"), index=False)
    A.SUB, A.IN_CSV = "mora_wide_multi", "mora/wide.csv"
    A.fetch(8)


def onset():
    W = events(); rows = []
    for r in W.itertuples():
        p = os.path.join(F.W, "mora_wide_multi", f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True); start = pd.Timestamp(str(z["start"]))
        E = []
        for x, fs, la, lo in zip(z["data"], z["fs"], z["lat"], z["lon"]):
            x = np.asarray(x, float)
            if km(la, lo, r.lat, r.lon) > ONSET_KM or not np.isfinite(x).all() or np.allclose(x, 0) or len(x) < 600 * fs:
                continue
            e = F._rms(ss.sosfiltfilt(ss.butter(4, [2, min(8, 0.45 * fs)], "bandpass", fs=float(fs), output="sos"), ss.detrend(x)), float(fs))
            E.append(np.log10(e / np.percentile(e, 20)))
        if len(E) < 3:
            rows.append(dict(id=r.id, clear=False, n_sta=len(E))); continue
        n = min(map(len, E)); st = np.median(np.array([e[:n] for e in E]), 0)
        tr = (pd.Timestamp(r.t_rep) - start).total_seconds(); w = r.tol_min * 60 + SEARCH_PAD_S
        lo, hi = int(max(0, tr - w)), int(min(n, tr + w))
        ip = lo + int(np.argmax(st[lo:hi])); a = ip
        while a > 5 and (st[a - 5:a] >= np.log10(2)).any():
            a -= 1
        t_on = start + pd.Timedelta(seconds=a)
        rows.append(dict(id=r.id, clear=bool(st[ip] >= np.log10(CLEAR_SNR)), n_sta=len(E), peak_snr=round(float(10 ** st[ip]), 1),
                         onset=t_on, peak_s_after_onset=ip - a, shift_s=round((t_on - pd.Timestamp(r.t0)).total_seconds()),
                         onset_vs_reported_s=round((t_on - pd.Timestamp(r.t_rep)).total_seconds())))
    O = pd.DataFrame(rows); print(O.to_string(index=False))
    V = W.merge(O, on="id"); V = V[V.clear].copy()
    V["t0"] = V.onset; V["t1"] = V.onset
    V.to_csv(os.path.join(D, "windows_v2.csv"), index=False)
    print(len(V), "clear of", len(W), "->", os.path.join(D, "windows_v2.csv"))


def fetch():
    A.SUB, A.IN_CSV = "mora_v2_multi", "mora/windows_v2.csv"
    A.fetch(8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["wide", "onset", "fetch"]); a = ap.parse_args()
    {"wide": wide, "onset": onset, "fetch": fetch}[a.step]()
