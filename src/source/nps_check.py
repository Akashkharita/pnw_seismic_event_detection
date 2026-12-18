"""Check the windows of the NPS geologic-event database references (src/subtype/mora_check.py windows): is the chosen
catalog event (largest within tol_min of the reported time) the reported event?

Per NPS event: every catalog event within max(tol_min, 10) min of the reported time (label, M, stations, location and its
distance to the reported place), and a figure of the fetched 12-min window: 2-8 Hz envelopes (2-s RMS, each scaled to
its own peak) of every station, sorted by distance to the reported place, with the reported time (red), the window's
onset (black) and the other catalog onsets (grey).
  ~/miniconda3/envs/surface/bin/python src/source/nps_check.py
Out: /data/wsd01/ak287/source/epoch/nps_check/ (candidates.csv, <id>.png, grid_<n>.png)
"""
import os, sys
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import feasibility as F                                        # noqa: E402

SUB = "/data/wsd01/ak287/subtype"
O = "/data/wsd01/ak287/source/epoch/nps_check"
DROP = {"mora136", "mora137", "mora42b"}


def km(lat1, lon1, lat2, lon2):
    return np.hypot((lon1 - lon2) * 111.32 * np.cos(np.radians(46.85)), (lat1 - lat2) * 110.57)


def main():
    W = pd.read_csv(os.path.join(SUB, "mora", "windows.csv")); E = pd.read_csv(os.path.join(SUB, "mora", "events_timed.csv"))
    W = W.merge(E[["id", "tol_min"]], on="id"); W = W[~W.id.isin(DROP)]
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "label", "M", "n_sta", "lat", "lon", "loc_spread_km", "d_summit_km"])
    rows = []
    for r in W.itertuples():
        t = pd.Timestamp(r.t_rep); w = pd.Timedelta(minutes=max(r.tol_min, 10))
        c = C[(C.t_onset >= t - w) & (C.t_onset <= t + w)].copy()
        c["dt_min"] = ((c.t_onset - t).dt.total_seconds() / 60).round(1); c["d_rep_km"] = km(c.lat, c.lon, r.lat, r.lon).round(1)
        c["chosen"] = c.id == r.cat_id; c["nps"] = r.id; c["cls"] = r.cls; c["in_tol"] = c.dt_min.abs() <= r.tol_min
        rows.append(c)
    K = pd.concat(rows); K.to_csv(os.path.join(O, "candidates.csv"), index=False)
    pd.set_option("display.width", 200)
    print(K[["nps", "cls", "dt_min", "in_tol", "chosen", "label", "M", "n_sta", "d_rep_km", "d_summit_km"]].to_string(index=False))
    figs = []
    for r in W.itertuples():
        p = os.path.join(SUB, "mora_multi", f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True); start = pd.Timestamp(str(z["start"]))
        d = [km(la, lo, r.lat, r.lon) for la, lo in zip(z["lat"], z["lon"])]; o = np.argsort(d)
        fig, a = plt.subplots(figsize=(9, 0.42 * len(o) + 1.2))
        for k, i in enumerate(o):
            x = np.asarray(z["data"][i], float); fs = float(z["fs"][i])
            if len(x) < 100 * fs or not np.isfinite(x).all() or np.allclose(x, 0):
                continue
            e = F._rms(ss.sosfiltfilt(ss.butter(4, [2, min(8, 0.45 * fs)], "bandpass", fs=fs, output="sos"), ss.detrend(x)), fs)
            e = e / np.percentile(e, 99.5)
            a.fill_between(np.arange(len(e)), k, k + 0.9 * np.clip(e, 0, 1), color="#2a78d6", lw=0)
            a.text(-5, k + 0.3, f"{str(z['stations'][i]).split('.')[1]} {d[i]:.0f} km", ha="right", fontsize=8)
        sec = lambda t: (pd.Timestamp(t) - start).total_seconds()
        c = K[K.nps == r.id]
        for t in c.t_onset[~c.chosen]:
            a.axvline(sec(t), color="#999", lw=0.8)
        a.axvline(sec(r.t_rep), color="#d03b3b", lw=2, label="reported"); a.axvline(sec(r.t0), color="k", lw=1.5, ls="--", label="window onset")
        a.set_xlim(0, len(e)); a.set_yticks([]); a.set_xlabel(f"s after {start:%Y-%m-%d %H:%M:%S} UTC")
        a.set_title(f"{r.id} {r.cls}: {r.note[:70]}", fontsize=9, loc="left"); a.legend(fontsize=7, loc="upper right")
        fig.tight_layout(); f = os.path.join(O, f"{r.id}.png"); fig.savefig(f, dpi=90); plt.close(fig); figs.append(f)
    print("figures", len(figs))


if __name__ == "__main__":
    main()
