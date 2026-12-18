import sys, numpy as np, pandas as pd, warnings
from scipy.signal import butter, sosfiltfilt
sys.path.insert(0, "src/subtype"); import loud_infra as LI
warnings.filterwarnings("ignore")
O = "/data/wsd01/ak287/subtype/infra_scan/long70"; eid = sys.argv[1]
r = pd.read_csv(f"{O}/events.csv").set_index("id").loc[eid]
S = np.load(f"{O}/wave/{eid}.npz", allow_pickle=True)["sites"].item()
print(eid, "s_t", r.s_t, "tail", r.tail, "dur", r.dur, "M", r.M, "lat/lon", r.lat, r.lon)
for q in sorted(S, key=lambda q: S[q]["d"]):
    s = S[q]; x = np.asarray(s["x"], float); fs = float(s["fs"])
    if np.any(np.std(x, 1) == 0): print(q, "dead"); continue
    x = sosfiltfilt(butter(4, [2, min(10, .45 * fs)], "bandpass", fs=fs, output="sos"), x - x.mean(1, keepdims=True), axis=1)
    T, Sm, P = LI.fk(x, fs, s["ll"]); sm = Sm.reshape(len(T), -1).max(1); nz = (T > -110) & (T < -20)
    snr = P / np.median(P[nz]); thr = np.quantile(sm[nz], .95)
    bi = [np.unravel_index(m.argmax(), m.shape) for m in Sm]; bz = LI.BAZ[[b for b, _ in bi]]; vv = LI.VEL[[v for _, v in bi]]
    exp = r.s_t + s["d"] / .34; exp_bz = LI.baz_to(s["lat"], s["lon"], r.lat, r.lon)
    k = np.argsort(-snr)[:1][0]
    hi = (snr > 3) & (T > -20)
    print(f"{q:5s} d {s['d']:5.1f} exp_t {exp:6.0f} exp_baz {exp_bz:4.0f} | peak snr {snr[k]:7.1f} at t {T[k]:5.0f} baz {bz[k]:4.0f} v {vv[k]:.2f} sem {sm[k]:.2f} thr {thr:.2f}",
          "| snr>3 windows t:", f"{T[hi].min():.0f}..{T[hi].max():.0f} n={hi.sum()}" if hi.any() else "-",
          "baz med", f"{np.median(bz[hi]):.0f}" if hi.any() else "-", "v med", f"{np.median(vv[hi]):.2f}" if hi.any() else "-")
