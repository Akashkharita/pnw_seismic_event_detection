"""Why does Rainier noise (rainier_noise.py) make v8 worse than v6? Diagnostics, no training.

H1 contamination: the "quiet" windows hold events v3 missed, so training labels them "no" and buries su in them.
   -> Z 1-20 Hz envelope peak/median and max STA/LTA per window, and what v3/v6/v8 call each window.
H2 spectrum: Rainier noise has a different spectral shape from PNWML noise.
   -> mean normalized Z PSD per set, and per station.
H3 components: Rainier noise is often Z-only (zeros on E/N), so "Z-only" becomes a noise cue.
   -> share of Z-only windows in Rainier/PNWML noise and in training events by class (Rainier stations and all).

Out (--out): windows.csv (one row per noise window), psd.csv, comps.csv, summary.txt, plus top_*.png.

python src/retrain/noise_diag.py --data /data/wsd01/ak287/quakexnet_retrain_vel --out /data/wsd01/ak287/noise_diag \
    --models v6=models/quakexnet_v6/best.pt v8=models/quakexnet_v8/best.pt
"""
import os, sys, argparse
import numpy as np, pandas as pd, h5py, torch
import scipy.signal as ss

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, ".."))
from train import Prep, predict_w, CLS, FS, WIN, RAINIER
from load_model import load_quakexnet

NW = 150 * FS


def metrics(X):
    """Per window: Z envelope peak/median (dB), max STA/LTA (1 s / 20 s), E/N present, Z PSD (Welch, normalized)."""
    b, a = ss.butter(4, [1 / 25, 20 / 25], btype="band")
    z = ss.filtfilt(b, a, X[:, 2].astype(np.float64), axis=-1)
    e = (z[:, :NW // FS * FS] ** 2).reshape(len(z), -1, FS).mean(-1)          # 1 s mean square
    pm = 10 * np.log10(e.max(1) / (np.median(e, 1) + 1e-30) + 1e-30)
    k = np.ones(20) / 20
    lta = np.stack([np.convolve(r, k, "valid") for r in e])[:, :-1]
    sta = e[:, 20:]
    sl = (sta / (lta + 1e-30)).max(1)
    f, p = ss.welch(X[:, 2].astype(np.float64), fs=FS, nperseg=512, axis=-1)
    band = (f >= 1) & (f <= 20)
    p = p[:, band] / (p[:, band].sum(1, keepdims=True) + 1e-30)
    hz = (np.abs(X[:, 0]).max(1) > 0) & (np.abs(X[:, 1]).max(1) > 0)
    return pm, sl, hz, f[band], p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="+", default=[])
    ap.add_argument("--n_pnwml", type=int, default=8000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda"
    rng = np.random.default_rng(0)

    rn = pd.read_csv(os.path.join(a.data, "rainier_noise.csv"))
    with h5py.File(os.path.join(a.data, "rainier_noise.h5")) as f:
        XR = f["X"][:]
    pn = pd.read_csv(os.path.join(a.data, "noise.csv"))
    pick = np.sort(rng.choice(len(pn), min(a.n_pnwml, len(pn)), replace=False))
    with h5py.File(os.path.join(a.data, "noise.h5")) as f:
        XP = f["X"][pick]
    pn = pn.iloc[pick].reset_index(drop=True)
    rn["set"], pn["set"] = "rainier", "pnwml"
    df = pd.concat([rn, pn], ignore_index=True)
    X = np.concatenate([XR, XP])

    pm, sl, hz, fq, P = metrics(X)
    df["peak_med_db"], df["stalta_max"], df["has_en"] = pm, sl, hz

    models = {"v3": load_quakexnet(device=dev).eval()}
    for nm in a.models:
        k, p = nm.split("=")
        m = load_quakexnet(device=dev); m.load_state_dict(torch.load(p, map_location=dev)); models[k] = m.eval()
    offs = [0, 25 * FS, 50 * FS]                                      # three 100 s windows per 150 s trace
    Xt = torch.tensor(X, device=dev)
    for k, m in models.items():
        prep = Prep(m, dev)
        pr = np.stack([predict_w(m, prep, Xt[:, :, o:o + WIN]) for o in offs], 1)   # (n, 3 offsets, 4 cls)
        ev = 1 - pr[..., CLS.index("no")]                                           # event probability
        j = ev.argmax(1)
        best = pr[np.arange(len(pr)), j]
        df[f"{k}_pev"] = ev.max(1)
        df[f"{k}_cls"] = np.array(CLS)[best.argmax(1)]
        for c in ["eq", "px", "su"]:
            df[f"{k}_{c}"] = best[:, CLS.index(c)]
    df.to_csv(os.path.join(a.out, "windows.csv"), index=False)

    # H2: mean normalized PSD per set and per Rainier station
    rows = [dict(group=g, n=int(m.sum()), **{f"{x:.2f}": v for x, v in zip(fq, P[m].mean(0))})
            for g, m in [("pnwml", (df.set == "pnwml").to_numpy()), ("rainier", (df.set == "rainier").to_numpy())]
            + [(s, ((df.set == "rainier") & (df.station_code == s)).to_numpy()) for s in rn.station_code.unique()]]
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "psd.csv"), index=False)

    # H3: component presence in training events (velocity build) by class
    ev = pd.read_csv(os.path.join(a.data, "events.csv"))
    with h5py.File(os.path.join(a.data, "events.h5")) as f:
        XE = f["X"]
        en = np.zeros(len(ev), bool)
        for i in range(0, len(ev), 4096):
            x = XE[i:i + 4096, :2]
            en[i:i + 4096] = (np.abs(x).max(-1) > 0).all(1)
    ev["has_en"] = en
    ev["rainier"] = ev.station_code.isin(RAINIER)
    comps = ev.groupby(["rainier", "cls"]).has_en.agg(["mean", "size"]).reset_index()
    comps.to_csv(os.path.join(a.out, "comps.csv"), index=False)

    with open(os.path.join(a.out, "summary.txt"), "w") as fo:
        def p(*s):
            print(*s); print(*s, file=fo)
        g = df.groupby("set")
        p("== H1 contamination ==")
        p(g[["peak_med_db", "stalta_max"]].describe(percentiles=[.5, .9, .99]).T.round(2).to_string())
        for t in [10, 15, 20]:
            p(f"share peak/median > {t} dB:", g.peak_med_db.apply(lambda s: round(float((s > t).mean()), 3)).to_dict())
        for k in models:
            p(f"{k}: share with event prob > 0.5:", g[f"{k}_pev"].apply(lambda s: round(float((s > .5).mean()), 3)).to_dict())
            p(f"{k}: class of the most event-like offset (event prob > 0.5):")
            p(df[df[f"{k}_pev"] > .5].groupby("set")[f"{k}_cls"].value_counts().unstack(fill_value=0).to_string())
        p("v6 event prob > 0.5 vs peak/median > 15 dB (rainier):")
        r = df[df.set == "rainier"]
        p(pd.crosstab(r.v3_pev > .5 if "v6_pev" not in r else r.v6_pev > .5, r.peak_med_db > 15).to_string())
        p("== H2 spectrum (Z, 1-20 Hz, normalized; share of power in bands) ==")
        bands = [(1, 3), (3, 6), (6, 10), (10, 20)]
        for nm, m in [("pnwml", (df.set == "pnwml").to_numpy()), ("rainier", (df.set == "rainier").to_numpy())]:
            p(nm, {f"{lo}-{hi}": round(float(P[m][:, (fq >= lo) & (fq < hi)].sum(1).mean()), 3) for lo, hi in bands})
        p("== H3 components (share with E and N) ==")
        p("noise:", g.has_en.mean().round(3).to_dict())
        p("rainier noise by station:", r.groupby("station_code").has_en.agg(["mean", "size"]).round(2).to_dict("index"))
        p("training events:"); p(comps.round(3).to_string())

    # plots: the most event-like Rainier windows by v6 (else v3) and by peak/median
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    key = "v6_pev" if "v6_pev" in df else "v3_pev"
    b, a2 = ss.butter(4, [1 / 25, 20 / 25], btype="band")
    for tag, col in [("model", key), ("peakmed", "peak_med_db")]:
        top = df[df.set == "rainier"].nlargest(24, col)
        fig, ax = plt.subplots(8, 3, figsize=(15, 16), sharex=True)
        for axi, (i, r) in zip(ax.flat, top.iterrows()):
            axi.plot(np.arange(NW) / FS, ss.filtfilt(b, a2, X[i, 2].astype(float)), lw=.3, c="k")
            axi.set_title(f"{r.station_code} {r.trace_start_time[:19]} pm={r.peak_med_db:.0f} {key}={r[key]:.2f} "
                          f"{r[key.replace('pev', 'cls')]}", fontsize=7)
            axi.set_yticks([])
        fig.tight_layout(); fig.savefig(os.path.join(a.out, f"top_{tag}.png"), dpi=90); plt.close(fig)
    # random sample, for reference
    smp = df[df.set == "rainier"].sample(24, random_state=0)
    fig, ax = plt.subplots(8, 3, figsize=(15, 16), sharex=True)
    for axi, (i, r) in zip(ax.flat, smp.iterrows()):
        axi.plot(np.arange(NW) / FS, ss.filtfilt(b, a2, X[i, 2].astype(float)), lw=.3, c="k")
        axi.set_title(f"{r.station_code} pm={r.peak_med_db:.0f} {key}={r[key]:.2f}", fontsize=7); axi.set_yticks([])
    fig.tight_layout(); fig.savefig(os.path.join(a.out, "random.png"), dpi=90); plt.close(fig)


if __name__ == "__main__":
    main()
