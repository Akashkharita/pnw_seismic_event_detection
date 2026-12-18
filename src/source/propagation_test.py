"""PhD phase 1, observational propagation test (4 Dec 2026): how do waveform features of one source change with distance?

Each clean Rainier reference (rock fall, snow avalanche; Nisqually 2011 rock-ice avalanches as their own group; groups
from rock_aval_clean.py) was recorded by 8-30 stations within ~25 km (full_net/wave_multi). The same source seen at
1-25 km is a natural experiment: a feature that changes with distance more than between source types cannot label
events unless it is corrected.

Location: the reference's own (ESEC, NPS); flow-log references only carry the volcano point, so they take the catalog
v3 location of the su whose onset falls in t0 - 30 .. t0 + 120 s (loc = 'catalog'), else they keep the volcano point
(loc = 'volcano', distances unreliable, left out of the distance fits).
Features per station (raw counts, detrended; window from labelled time - 120 s; noise -115..-30 s; event = the
1-20 Hz 2-s RMS envelope from the first sample > 2x noise before its peak to the last > 2x noise after it):
  snr_db     peak / noise of the 1-20 Hz envelope
  dur_s      seconds above max(1/4 peak, 2x noise)
  rise_s     peak time minus event start
  hf_db      energy 10-18 Hz over 1-10 Hz inside the event (18 Hz: every channel has fs >= 40)
  spiky      excess kurtosis of the 5-18 Hz 0.25-s RMS envelope inside the event (isolated impacts -> high)
Tests
  per feature and class: Theil-Sen slope vs distance (per event, median over events) and the share of its spread
  explained by distance; rock vs avalanche AUC per distance bin (per event, median of its stations in the bin)
  ~/miniconda3/envs/surface/bin/python src/source/propagation_test.py
Out: /data/wsd01/ak287/source/epoch/propagation/{stations.parquet, events.csv, result.json}
"""
import os, json
from multiprocessing import Pool
import numpy as np, pandas as pd
import scipy.signal as ss
from scipy.stats import theilslopes, kurtosis
from sklearn.metrics import roc_auc_score

E = "/data/wsd01/ak287/source/epoch"; WM = f"{E}/full_net/wave_multi"; O = f"{E}/propagation"
PRE, FEATS = 120.0, ["snr_db", "dur_s", "rise_s", "hf_db", "spiky"]
BINS = [0, 3, 6, 10, 15, 30]


def rms(y, fs, w, step):
    n, k = int(w * fs), max(int(step * fs), 1); c = np.cumsum(np.r_[0, y ** 2]); i = np.arange(0, len(y) - n, k)
    return np.sqrt((c[i + n] - c[i]) / n)


def station_feats(x, fs, off):
    x = ss.detrend(np.asarray(x, float))
    if len(x) < (off + 60) * fs or np.allclose(x, 0) or fs < 40:
        return None
    bp = lambda lo, hi: ss.sosfiltfilt(ss.butter(4, [lo, min(hi, 0.45 * fs)], "bandpass", fs=fs, output="sos"), x)
    e = rms(bp(1, 20), fs, 2.0, 1.0); t = np.arange(len(e)) - off
    pre = e[(t >= -115) & (t < -30)]
    if len(pre) < 30 or not np.median(pre) > 0:
        return None
    nz = np.median(pre); sr = (t >= -30) & (t <= 200)
    ip = int(np.flatnonzero(sr)[np.argmax(e[sr])]); a, b = ip, ip
    while a > 0 and e[a - 1] > 2 * nz:
        a -= 1
    while b < len(e) - 1 and e[b + 1] > 2 * nz:
        b += 1
    thr = max(0.25 * e[ip], 2 * nz); k0, k1 = int(a * fs), int((b + 2) * fs)
    lo_, hi_ = bp(1, 10), bp(10, 18)
    h = rms(bp(5, 18), fs, 0.25, 0.125); th = np.arange(len(h)) * 0.125 - off; seg = h[(th >= t[a]) & (th <= t[b] + 2)]
    return dict(snr_db=float(20 * np.log10(e[ip] / nz)), dur_s=float((e[a:b + 1] >= thr).sum()), rise_s=float(ip - a),
                hf_db=float(10 * np.log10(np.sum(hi_[k0:k1] ** 2) / np.sum(lo_[k0:k1] ** 2))),
                spiky=float(kurtosis(seg)) if len(seg) >= 16 else np.nan, t_peak=float(t[ip]))


def km(la1, lo1, la2, lo2):
    k = 111.32 * np.cos(np.radians(46.85)); return np.hypot((lo2 - lo1) * k, (la2 - la1) * 110.57)


def one(r):
    z = np.load(f"{WM}/{r['id']}.npz", allow_pickle=True)
    off = (pd.Timestamp(r["t0"]) - pd.Timestamp(str(z["start"]))).total_seconds()
    out = []
    for i in range(len(z["data"])):
        f = station_feats(z["data"][i], float(z["fs"][i]), off)
        if f is None:
            continue
        out.append(dict(id=r["id"], group=r["group"], sta=str(z["stations"][i]), cha=str(z["channel"][i]), fs=float(z["fs"][i]),
                        d_km=float(km(r["lat"], r["lon"], float(z["lat"][i]), float(z["lon"][i]))), **f))
    return out


def locate(U):
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "label", "lat", "lon", "M"])
    c["t"] = pd.to_datetime(c.onset_utc, utc=True, format="ISO8601"); c = c.dropna(subset=["lat"]).sort_values("t")
    U["loc"] = np.where(U.source == "flow log", "volcano", "own")
    for k, r in U[U.source == "flow log"].iterrows():
        t0 = pd.Timestamp(r.t0); m = c[(c.t >= t0 - pd.Timedelta(seconds=30)) & (c.t <= t0 + pd.Timedelta(seconds=120))]
        if len(m):
            j = m.M.fillna(-9).idxmax(); U.loc[k, ["lat", "lon", "loc"]] = [c.lat[j], c.lon[j], "catalog"]
    return U


def main():
    os.makedirs(O, exist_ok=True)
    U = pd.read_csv(f"{E}/rock_aval_clean/features.csv", usecols=["id", "cls", "t0", "source", "lat", "lon", "group", "unsure"])
    U = locate(U[U.group != "noise"].reset_index(drop=True)); U.to_csv(f"{O}/events.csv", index=False)
    print(U.groupby(["group", "loc"]).size().to_string(), flush=True)
    with Pool(16) as p:
        S = pd.DataFrame([x for y in p.map(one, U.to_dict("records")) for x in y])
    S = S.merge(U[["id", "loc", "unsure"]], on="id"); S.to_parquet(f"{O}/stations.parquet", index=False)
    G = S[(S["loc"] != "volcano") & (S.snr_db >= 10)]
    res = dict(n_events=G.groupby("group").id.nunique().to_dict(), n_rows=len(G), slopes={}, auc_by_bin={})
    for f in FEATS:
        res["slopes"][f] = {}
        for grp, g in G.groupby("group"):
            sl, r2 = [], []
            for _, e in g.groupby("id"):
                if len(e) >= 5 and np.ptp(e.d_km) >= 5:
                    s_, i_, _, _ = theilslopes(e[f], e.d_km); sl.append(s_)
                    r2.append(float(np.corrcoef(e[f], e.d_km)[0, 1] ** 2) if e[f].std() > 0 else 0.0)
            res["slopes"][f][grp] = dict(n=len(sl), slope_per_km=round(float(np.median(sl)), 3) if sl else None,
                                         r2_median=round(float(np.median(r2)), 2) if r2 else None)
        res["auc_by_bin"][f] = {}
        RA = G[G.group.isin(["rockfall", "snow avalanche"])].assign(bin=lambda d: pd.cut(d.d_km, BINS))
        for b, g in RA.groupby("bin"):
            ev = g.groupby(["id", "group"])[f].median().reset_index().dropna()
            y = (ev.group == "snow avalanche").astype(int)
            if y.nunique() == 2 and min(y.sum(), (1 - y).sum()) >= 4:
                u = roc_auc_score(y, ev[f]); res["auc_by_bin"][f][str(b)] = dict(auc=round(float(max(u, 1 - u)), 3), aval_higher=bool(u > 0.5),
                                                                                n_rock=int((y == 0).sum()), n_aval=int(y.sum()))
        print(f, json.dumps(res["slopes"][f]), json.dumps(res["auc_by_bin"][f]), flush=True)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1)
    print("PROP_DONE", flush=True)


if __name__ == "__main__":
    main()
