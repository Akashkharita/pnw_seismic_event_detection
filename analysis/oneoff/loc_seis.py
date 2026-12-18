"""Seismic location of logR129 for comparison: (a) amplitude-decay grid fit on 2-8 Hz peak envelopes,
(b) onset-time grid fit (v free). Prints seismic onset (origin) time relative to catalog t0."""
import sys, numpy as np
from scipy.signal import butter, sosfiltfilt, hilbert
EID = sys.argv[1] if len(sys.argv) > 1 else "logR129"
z = np.load(f"/data/wsd01/ak287/source/epoch/full_net/wave_multi/{EID}.npz", allow_pickle=True)
import pandas as _pd; _E = _pd.read_csv("/data/wsd01/ak287/source/epoch/env_store/events.csv").set_index("id")
FLOW = (float(_E.loc[EID, "lat"]), float(_E.loc[EID, "lon"])); SUMMIT = (46.8529, -121.7604)
OFF = 120.0
def km(la1, lo1, la2, lo2): return np.hypot((la1 - la2) * 111.19, (lo1 - lo2) * 111.19 * np.cos(np.radians(46.85)))
A, on, la, lo, st = [], [], [], [], []
for i, s in enumerate(z["stations"]):
    x = np.asarray(z["data"][i], float); fs = float(z["fs"][i])
    if len(x) < 200 * fs or np.allclose(x, 0): continue
    y = sosfiltfilt(butter(4, [2, 8], "bandpass", fs=fs, output="sos"), x - x.mean()) / float(z["scale"][i])
    e = np.abs(hilbert(y)); k = int(1 * fs); e = np.convolve(e, np.ones(k) / k, "same"); t = np.arange(len(e)) / fs - OFF
    nz = np.median(e[(t > -110) & (t < -50)]); w = (t > -60) & (t < 200)
    pk = e[w].max()
    if pk < 5 * nz: continue
    ab = np.where(w & (e > 4 * nz))[0]
    A.append(pk); on.append(t[ab[0]]); la.append(z["lat"][i]); lo.append(z["lon"][i]); st.append(s)
A, on, la, lo = map(np.array, (A, on, la, lo)); print("stations with signal:", len(A))
o = np.argsort(km(la, lo, *FLOW))
for k in o[:12]: print(f"  {st[k]:9s} d_flow={km(la[k], lo[k], *FLOW):5.1f}  onset={on[k]:+6.1f}s  logA={np.log10(A[k]):.2f}")
gla = np.arange(46.75, 46.96, 0.002); glo = np.arange(-121.92, -121.60, 0.0027)
LA, LO = np.meshgrid(gla, glo, indexing="ij")
R = np.sqrt(km(LA[..., None], LO[..., None], la, lo) ** 2 + 1.0)
# (a) amplitude: log A = a - n log r - k r, body/surface mix n=1, k from Q (f=5 Hz, Q=30, v=1.8): pi f /(Q v) ~ 0.29/km
best = None
for n in (0.5, 1.0):
    for kk in (0.1, 0.2, 0.3):
        pred = -n * np.log10(R) - kk * R / np.log(10); res = np.log10(A) - pred; a = np.median(res, -1)
        mis = np.abs(res - a[..., None]).mean(-1); j = np.unravel_index(mis.argmin(), mis.shape)
        print(f"amp n={n} k={kk}: {LA[j]:.4f},{LO[j]:.4f} mis={mis[j]:.3f}  d_flow={km(LA[j], LO[j], *FLOW):.1f} d_summit={km(LA[j], LO[j], *SUMMIT):.1f}")
        if best is None or mis[j] < best[0]: best = (mis[j], LA[j], LO[j])
# (b) onset times, near stations only (<= 15 km from network centroid of signal)
for v in (1.5, 2.0, 2.5, 3.0):
    res = on - R / v; t0 = np.median(res, -1); mis = np.abs(res - t0[..., None]).mean(-1); j = np.unravel_index(mis.argmin(), mis.shape)
    print(f"onset v={v}: {LA[j]:.4f},{LO[j]:.4f} t0={t0[j]:+.1f}s mis={mis[j]:.2f}s d_flow={km(LA[j], LO[j], *FLOW):.1f} d_summit={km(LA[j], LO[j], *SUMMIT):.1f}")
