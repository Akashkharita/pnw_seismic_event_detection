"""Envelope shape of the reference events: do rockfalls decay faster ("triangular") than snow avalanches ("spindle")?
(10 Dec 2026, the user's observation from the Reference Gallery.)

Per event, every vertical station within DMAX km with peak SNR >= SNR_MIN dB (Rainier refs: full_net/wave_multi;
ESEC Cascades / Alps: the 1-3 wave3c sites, any distance):
  envelope   2-8 Hz Hilbert envelope, SMOOTH-s moving average; noise = median over t0 - 55 ... t0 - 10 s; peak in
             t0 - 30 ... t0 + 150 s
  rise10     peak time minus the last time before it that the envelope was below peak / sqrt(10) (-10 dB)
  decay10    first time after the peak that the envelope drops below -10 dB, minus the peak time
  width10    rise10 + decay10;  asym = decay10 / width10 (1 = all of the width after the peak)
  full3      share of width10 spent above -3 dB (spindle -> large, sharp peak -> small)
  dec_slope  dB per s from the peak to the -10 dB point after it (10 / decay10)
  rise20, decay20, asym20   the same at -20 dB, only where the station's peak SNR >= 30 dB (else NaN): the slow tail
Event value = median over its stations. Classes from the gallery's cleaned group.
Tests: rockfall vs snow avalanche (Mann-Whitney, AUC), each metric and network duration (dur_e_bb_r) for comparison;
does shape add anything once duration is known (leave-one-out logistic AUC, duration alone vs duration + shape metric).
Robustness: DMAX 8 / 15 km, SMOOTH 1 / 3 s; ESEC Cascades + Alps as an independent set.
  ~/miniconda3/envs/surface/bin/python src/subtype/decay_shape.py
Out: /data/wsd01/ak287/subtype/decay_shape/{stations.csv, events.csv, stack.npz, shape.png}
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
from scipy.signal import hilbert
from scipy.stats import mannwhitneyu
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); GAL = os.path.join(HERE, "..", "..", "dashboard", "ref_gallery")
sys.path.insert(0, GAL)
import build_data as B                                         # noqa: E402

O = "/data/wsd01/ak287/subtype/decay_shape"
SNR_MIN = 20.0
METRICS = ["rise10", "decay10", "width10", "asym", "full3", "dec_slope", "rise20", "decay20", "asym20"]


def env(x, fs, off, smooth):
    y = B.bp(x, fs, 2.0, 8.0); n = max(1, int(smooth * fs)); e = np.convolve(np.abs(hilbert(y)), np.ones(n) / n, "same")
    return np.arange(len(y)) / fs - off, e


def shape(t, e):
    noise = float(np.median(e[(t >= -55) & (t < -10)])) + 1e-20
    sr = (t >= -30) & (t <= 150); ip = int(np.argmax(np.where(sr, e, -np.inf))); pk = e[ip]; snr = 20 * np.log10(pk / noise)
    lo = pk / np.sqrt(10)
    b = np.where(e[:ip] < lo)[0]; a = np.where(e[ip:] < lo)[0]
    if not len(b) or not len(a):
        return None
    i0, i1 = b[-1], ip + a[0]; rise, dec = t[ip] - t[i0], t[i1] - t[ip]; w = rise + dec
    r20 = d20 = np.nan
    b2 = np.where(e[:ip] < pk / 10)[0]; a2 = np.where(e[ip:] < pk / 10)[0]
    if snr >= 30 and len(b2) and len(a2):
        r20, d20 = t[ip] - t[b2[-1]], t[ip + a2[0]] - t[ip]
    return dict(snr=snr, rise20=r20, decay20=d20, asym20=d20 / (r20 + d20), t_pk=t[ip], rise10=rise, decay10=dec, width10=w, asym=dec / w, full3=float(np.mean(e[i0:i1] > pk / np.sqrt(2))),
                dec_slope=10 / max(dec, 1e-3), noise_rel=noise / pk)


def measure(E, dmax, smooth, keep_env=False):
    rows, stack = [], []
    for e in E:
        t0 = pd.Timestamp(e["t_utc"], tz="UTC")
        try:
            V = B._vertical(pd.Series(dict(id=e["id"])), t0)
        except Exception:
            continue
        for sta, dk, la, lo, sc, x, fs, off in V:
            if (e["region"] == "Rainier" and dk > dmax) or len(x) < (off + 160) * fs or np.allclose(x, 0):
                continue
            t, en = env(x, fs, off, smooth); s = shape(t, en)
            if s is None or s["snr"] < SNR_MIN:
                continue
            rows.append(dict(id=e["id"], group=e["group"], region=e["region"], sta=sta, d=dk, **s))
            if keep_env:
                g = np.arange(-30, 120.01, 0.5); stack.append((e["id"], e["group"], dk, np.interp(g + s["t_pk"], t, en) / en.max()))
    return pd.DataFrame(rows), stack


def auc(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    if len(a) < 3 or len(b) < 3:
        return np.nan, np.nan
    u, p = mannwhitneyu(a, b); return u / (len(a) * len(b)), p


def loo_auc(X, y):
    from sklearn.linear_model import LogisticRegression
    X = np.asarray(X, float); s = np.zeros(len(y))
    for i in range(len(y)):
        m = np.ones(len(y), bool); m[i] = False
        mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
        s[i] = LogisticRegression(C=1.0).fit((X[m] - mu) / sd, y[m]).predict_proba(((X[i] - mu) / sd)[None])[0, 1]
    return auc(s[y == 1], s[y == 0])[0]


def table(R, G, tag):
    ev = R.groupby("id").agg(group=("group", "first"), n=("sta", "size"), **{m: (m, "median") for m in METRICS})
    ev["dur"] = ev.index.map(G)
    print(f"\n== {tag}: events with >= 1 station:", ev.group.value_counts().to_dict())
    print(ev.groupby("group")[METRICS + ["dur"]].median().round(2).to_string())
    ra, sa = ev[ev.group == "snow avalanche"], ev[ev.group == "rockfall"]
    for m in METRICS + ["dur"]:
        a, p = auc(sa[m], ra[m]); print(f"  {m:9s} rockfall vs snow aval: AUC(rock > aval) {a:.2f}  p {p:.3f}")
    rr = pd.concat([ra, sa]).dropna(subset=["dur"]); y = (rr.group == "snow avalanche").to_numpy(int)
    if len(rr) >= 10 and y.sum() >= 3 and (1 - y).sum() >= 3:
        base = loo_auc(np.log(rr[["dur"]]), y)
        add = {m: loo_auc(np.c_[np.log(rr.dur), rr[m]], y) for m in ["decay10", "asym", "full3", "dec_slope"]}
        print(f"  LOO logistic AUC (aval vs rock): duration alone {base:.2f}; + " + ", ".join(f"{k} {v:.2f}" for k, v in add.items()))
    return ev


def main():
    os.makedirs(O, exist_ok=True)
    D = json.loads(open(os.path.join(GAL, "data.js")).read()[len("window.REF="):-1]); E = D["events"]
    G = {e["id"]: e.get("dur_e_bb_r") for e in E}
    rain = [e for e in E if e["region"] == "Rainier"]; esec = [e for e in E if e["region"] != "Rainier"]
    R, stack = measure(rain, 15.0, 2.0, keep_env=True)
    R.to_csv(os.path.join(O, "stations.csv"), index=False)
    ev = table(R, G, "Rainier refs, <= 15 km, 2 s smoothing (main)"); ev.to_csv(os.path.join(O, "events.csv"))
    for dmax, sm in [(8.0, 2.0), (15.0, 1.0), (15.0, 3.0)]:
        table(measure(rain, dmax, sm)[0], G, f"Rainier refs, <= {dmax:.0f} km, {sm:.0f} s smoothing")
    table(measure(esec, 999, 2.0)[0], G, "ESEC Cascades + Alps (independent, 1-3 sites, any distance)")
    ids, grp, dk, A = zip(*stack)
    np.savez_compressed(os.path.join(O, "stack.npz"), ids=np.array(ids), group=np.array(grp), d=np.array(dk), env=np.array(A),
                        t=np.arange(-30, 120.01, 0.5))
    plot(np.array(grp), np.array(ids), np.array(A), ev)
    print("DECAY_SHAPE_DONE")


def plot(grp, ids, A, ev):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    t = np.arange(-30, 120.01, 0.5); C = {"rockfall": "#b45309", "snow avalanche": "#1d4ed8", "ice fall": "#0e7490", "rock-ice avalanche": "#7c3aed"}
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
    for g, c in C.items():
        m = grp == g
        if not m.any():
            continue
        ev_ids = np.unique(ids[m]); per = np.array([np.median(A[ids == i], 0) for i in ev_ids])   # one curve per event
        med = np.median(per, 0); q1, q3 = np.percentile(per, [25, 75], 0)
        ax[0].plot(t, med, c=c, lw=2, label=f"{g} ({len(ev_ids)})"); ax[0].fill_between(t, q1, q3, color=c, alpha=.12)
        ax[1].plot(t, 20 * np.log10(np.maximum(med, 1e-3)), c=c, lw=2)
    ax[0].set(xlabel="s from envelope peak", ylabel="envelope / peak (linear)", title="Median envelope per class (IQR shaded)", xlim=(-30, 120))
    ax[1].set(xlabel="s from envelope peak", ylabel="dB re peak", title="Same, in dB", xlim=(-30, 120), ylim=(-30, 2))
    ax[0].legend(frameon=False)
    for g, c in C.items():
        s = ev[ev.group == g]; ax[2].scatter(s.rise10, s.decay10, c=c, s=30, label=g)
    ax[2].set(xscale="log", yscale="log", xlabel="rise to peak from -10 dB (s)", ylabel="decay from peak to -10 dB (s)",
              title="Each event (median of stations <= 15 km)")
    lim = [0.5, 200]; ax[2].plot(lim, lim, c="grey", lw=.8, ls="--"); ax[2].set(xlim=lim, ylim=lim)
    fig.tight_layout(); fig.savefig(os.path.join(O, "shape.png"), dpi=130)


if __name__ == "__main__":
    main()
