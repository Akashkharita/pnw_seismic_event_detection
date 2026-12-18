"""What changed in the waveforms of the detector-su events that v13 calls su less often after 2022? The same 346
RCS + LO2 events as v13_probe.py (detector su at both stations, past the catalog size cut), measured on the v13 input
(relabel_stream.read_station + window -> event_net.station_arrays: Z velocity, 50 Hz) band-passed 1-20 Hz:
  duration:  time the 1 s envelope stays above 2x the pre-event noise (median envelope, tref-100 .. tref-30 s)
             around its peak in tref-20 .. tref+120 s,
  rise:      start to envelope peak; emergence = rise / duration (impulsive -> 0, emergent cigar -> ~0.3-0.5),
  fc:        spectral centroid (Hz) over the event, and FI = log10(mean amplitude 10-20 Hz / 1-5 Hz),
  kurt:      kurtosis of the trace over the event (impulsiveness),
  snr:       envelope peak / noise.
Per station: the median per era, the Mann-Whitney p of the era difference, and the median for v13 su against v13
px calls (which feature v13 reads as px).

  ~/miniconda3/envs/surface/bin/python src/trends/v13_features.py
Out: data/trends/v13_features.txt / .json; /data/wsd01/ak287/trends/v13_probe/features.csv
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
from old_trend import TR

OUT = "/data/wsd01/ak287/trends/v13_probe"
STA = ["UW.RCS", "UW.LO2"]
T_OFF = 25
FEAT = ["duration", "rise", "emergence", "fc", "FI", "kurt", "snr"]


def measure(v, fs, pre):
    import scipy.signal as ss
    from scipy.ndimage import uniform_filter1d
    from scipy.stats import kurtosis
    x = ss.sosfiltfilt(ss.butter(4, [1, 20], "bandpass", fs=fs, output="sos"), v)
    env = np.sqrt(np.maximum(uniform_filter1d(x ** 2, fs), 0))
    i = lambda s: int((pre + s) * fs)
    noise = np.median(env[i(-100):i(-30)]) + 1e-30
    a, b = i(-20), i(120)
    p = a + int(np.argmax(env[a:b]))
    lo = env < 2 * noise
    s = p - (np.argmax(lo[:p][::-1]) if lo[:p].any() else p)
    e = p + (np.argmax(lo[p:]) if lo[p:].any() else len(env) - p)
    seg = x[s:max(e, s + fs)]
    f, P = ss.welch(seg, fs=fs, nperseg=min(256, len(seg)))
    band = (f >= 1) & (f <= 20)
    A = np.sqrt(P)
    hi, lw = A[(f >= 10) & (f <= 20)].mean(), A[(f >= 1) & (f <= 5)].mean()
    dur = (e - s) / fs
    return dict(duration=dur, rise=(p - s) / fs, emergence=(p - s) / max(e - s, 1), fc=float((f[band] * P[band]).sum() / P[band].sum()),
                FI=float(np.log10(hi / lw)), kurt=float(kurtosis(seg)), snr=float(env[p] / noise))


def one_day(args):
    import relabel_stream as RS
    from event_net import station_arrays, PRE, POST, FS
    day, rows = args
    out = []
    for ns in STA:
        try:
            raw = RS.read_station(ns, day)
        except Exception:
            continue
        for r in rows:
            t = RS.utc(pd.Timestamp(r["tcat"]) - pd.Timedelta(T_OFF, "s"))
            try:
                s = station_arrays(RS.window(raw, t - PRE - 20, t + POST + 20), t)
            except Exception:
                s = None
            if s is None:
                continue
            v = s[1][2].astype(np.float64) * s[2]
            out.append(dict(id=r["id"], station=ns, **measure(v, FS, PRE)))
    return out


def main():
    from scipy.stats import mannwhitneyu
    f = os.path.join(OUT, "features.csv")
    R = pd.read_csv(os.path.join(OUT, "rows.csv"))
    R = R[(R.path == "prod") & (R.model == "v13")]
    if not os.path.exists(f):
        P = pd.read_csv("/data/wsd01/ak287/trends/pair_trace.csv")
        P = P[P.id.isin(set(R.id))]
        ev = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "t"])
        ev["id"] = "v2_" + ev.event_id.astype(str)
        P = P.merge(ev.rename(columns={"t": "tcat"})[["id", "tcat"]], on="id")
        jobs = [(d, g[["id", "tcat"]].to_dict("records")) for d, g in P.groupby(P.day.astype(str).str[:10])]
        with Pool(12) as p:
            F = pd.DataFrame([x for xs in p.imap_unordered(one_day, jobs) for x in xs])
        F.to_csv(f, index=False)
    F = pd.read_csv(f).merge(R[["id", "station", "era", "p_eq", "p_px", "p_su"]], on=["id", "station"])
    F["vote"] = np.array(["eq", "px", "su"])[F[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1)]
    T = [f"events {F.id.nunique()}, station rows {len(F)}"]
    out = {}
    for ns, g in F.groupby("station"):
        T.append(f"\n{ns}: median 2018-21 | 2022-25 | Mann-Whitney p   ||   v13 su vote | v13 px vote (both eras) | Spearman with p_su")
        for c in FEAT:
            a, b = g[c][g.era == "2018-21"].dropna(), g[c][g.era == "2022-25"].dropna()
            su, px = g[c][g.vote == "su"], g[c][g.vote == "px"]
            pv = float(mannwhitneyu(a, b).pvalue)
            rho = float(g[[c, "p_su"]].corr("spearman").iloc[0, 1])
            out[f"{ns} {c}"] = dict(pre=round(float(a.median()), 3), post=round(float(b.median()), 3), p=round(pv, 4),
                                    v13_su=round(float(su.median()), 3), v13_px=round(float(px.median()), 3), rho=round(rho, 2))
            T.append(f"  {c:10s} {a.median():8.3f} | {b.median():8.3f} | p {pv:.3f}   ||  {su.median():8.3f} | {px.median():8.3f}  (n {len(su)}/{len(px)})  rho {rho:+.2f}")
    open(os.path.join(TR, "v13_features.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "v13_features.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
