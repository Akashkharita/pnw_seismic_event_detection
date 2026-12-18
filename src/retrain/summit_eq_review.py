"""Waveforms and spectrograms of the summit PNSN earthquakes the deployed model calls su, next to summit eq it gets
right and PNSN su, for a by-eye review (summit_pick_diag.py: the errors are mostly located above sea level).

Events: consistent PNSN matches within 10 km of the summit (summit_pick_diag), 2010-2022, N per group:
  eq_su_shallow  PNSN eq, model su, PNSN depth <= -1.5 km (above sea level)
  eq_su_deep     PNSN eq, model su, depth >= 1 km
  eq_eq          PNSN eq, model eq, depth 0 .. 4 km
  su_su          PNSN su, model su
Waveforms from pnwstore, PNSN origin - 60 .. +120 s (pick_summit.fetch_one), every station within 22 km.

    ~/miniconda3/envs/surface/bin/python src/retrain/summit_eq_review.py --out /data/wsd01/ak287/summit_eq_review
Out: events.csv, wave/<id>.npz, fig/<id>.png, spectra.png
"""
import os, sys, argparse
from multiprocessing import get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strength_diag import EN, RELABEL, MATCH, CL, Q, AMP, PICK   # noqa: E402
from pick_summit import STATIONS, km, SR, WIN_PRE, fetch_one     # noqa: E402

N = 20
GROUPS = {"eq_su_shallow": "PNSN eq above sea level, model su", "eq_su_deep": "PNSN eq >= 1 km deep, model su",
          "eq_eq": "PNSN eq 0-4 km deep, model eq", "su_su": "PNSN su, model su"}


def sample(out):
    C = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))["C"].reset_index(drop=True)
    P = pd.read_csv(MATCH)[["evid", "t", "lat", "lon"]].drop_duplicates("evid").set_index("evid")
    t0 = pd.to_datetime(C.evid.map(P.t), utc=True, format="ISO8601")
    dt = (pd.to_datetime(C.tref, utc=True, format="ISO8601") - t0).dt.total_seconds()
    tp = np.where(C.etype == "su", 0, np.hypot(C.dist.fillna(0), 8) / 6.0)
    C = C[(dt >= tp - 8) & (dt <= tp + 12) & (C.dist <= 10) & C.etype.isin(["eq", "su"])].copy()
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    p = clf.predict_proba(C[Q + AMP + PICK])
    C["pred"] = np.array(CL)[p.argmax(1)]
    for i, c in enumerate(CL):
        C[f"p_{c}"] = p[:, i].round(3)
    D = pd.read_csv(os.path.join(HERE, "..", "..", "data", "label_rules", "pnsn_eq_100km.csv"))[["id", "depth"]]
    C = C.merge(D.rename(columns={"id": "evid"}), on="evid", how="left")
    C["t0"], C["lat"], C["lon"] = C.evid.map(P.t), C.evid.map(P.lat), C.evid.map(P.lon)
    sel = {"eq_su_shallow": (C.etype == "eq") & (C.pred == "su") & (C.depth <= -1.5),
           "eq_su_deep": (C.etype == "eq") & (C.pred == "su") & (C.depth >= 1),
           "eq_eq": (C.etype == "eq") & (C.pred == "eq") & C.depth.between(0, 4),
           "su_su": (C.etype == "su") & (C.pred == "su")}
    E = pd.concat([C[k].sample(min(N, k.sum()), random_state=0).assign(group=g) for g, k in sel.items()])
    E["catalog_id"] = E.id
    E["id"] = E.group + "_" + E.evid
    E["tref"] = E.t0                                    # fetch window around the PNSN origin
    E = E.sort_values(["group", "t0"])
    E.to_csv(os.path.join(out, "events.csv"), index=False)
    print(E.group.value_counts().to_dict())
    return E


def picks_for(E):
    """Picker maxima of the relabel run, times relative to the PNSN origin."""
    rows = []
    for day, g in E.groupby(pd.to_datetime(E.tref_cat, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")):
        pk = pd.read_csv(os.path.join(RELABEL, day, "picks.csv"))
        pk = pk[pk.id.isin(g.catalog_id)]
        off = (pd.to_datetime(pk.id.map(g.set_index("catalog_id").tref_cat), utc=True, format="ISO8601")
               - pd.to_datetime(pk.id.map(g.set_index("catalog_id").t0), utc=True, format="ISO8601")).dt.total_seconds() - WIN_PRE
        for c in ["volpick_P", "volpick_S", "stead_P", "stead_S", "a4_P", "a4_E"]:
            pk[c + "_t"] = pk[c + "_t"] + off
        rows.append(pk.assign(id=pk.id.map(g.set_index("catalog_id").id)))
    return pd.concat(rows)


def bandpass(x, lo=1.0, hi=20.0):
    from scipy.signal import butter, sosfiltfilt
    return sosfiltfilt(butter(4, [lo, hi], "bandpass", fs=SR, output="sos"), x - x.mean())


def plot_one(args):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram
    r, pk, out = args
    f = os.path.join(out, "wave", f"{r['id']}.npz")
    if not os.path.exists(f):
        return r["id"], None
    z = np.load(f)
    data, stas = z["data"], [str(s) for s in z["stations"]]
    if not len(stas):
        return r["id"], None
    d = np.array([km(STATIONS[s][0], STATIONS[s][1], r["lat"], r["lon"]) for s in stas])
    t = np.arange(data.shape[2]) / SR - WIN_PRE
    w = (t >= -10) & (t <= 50)
    zf = np.array([bandpass(x[0]) for x in data])
    snr = np.array([np.abs(x[(t > 0) & (t < 20)]).max() / (np.median(np.abs(x[(t > -50) & (t < -5)])) + 1e-12) for x in zf])
    keep = np.argsort(d)[:10]
    keep = keep[snr[keep] > 3] if (snr[keep] > 3).sum() >= 3 else keep[:6]
    fig = plt.figure(figsize=(12, 5.2), dpi=80)
    ax = fig.add_axes([0.11, 0.1, 0.46, 0.8])
    pp = pk[pk.id == r["id"]].set_index("station")
    for j, k in enumerate(keep):
        y = zf[k][w]; y = y / (np.abs(y).max() + 1e-12)
        ax.plot(t[w], j + 0.45 * y, lw=0.5, color="k")
        if stas[k] in pp.index:
            q = pp.loc[stas[k]]
            for c, col in [("volpick_P", "tab:blue"), ("volpick_S", "tab:red"), ("a4_E", "tab:green"), ("a4_P", "tab:orange")]:
                if q[c] >= 0.3 and -10 <= q[c + "_t"] <= 50:
                    ax.plot([q[c + "_t"]] * 2, [j - 0.45, j + 0.45], color=col, lw=1.2 + q[c], alpha=0.8)
    ax.set_yticks(range(len(keep)))
    ax.set_yticklabels([f"{stas[k].split('.')[1]} {d[k]:.1f}km {STATIONS[stas[k]][2]/1000:.1f}" for k in keep], fontsize=7)
    ax.set_xlim(-10, 50); ax.set_xlabel("s after PNSN origin (Z, 1-20 Hz, normalised)")
    ax.set_title("blue volpick P, red volpick S, green a4 E (eq P), orange a4 P (su onset); >= 0.3, width ~ prob", fontsize=8)
    k = keep[0]
    for i, (lo, hi) in enumerate([(0.55, 0.9), (0.1, 0.45)]):
        kk = keep[min(i * 2, len(keep) - 1)]
        a2 = fig.add_axes([0.63, lo, 0.34, hi - lo])
        x = data[kk][0][(t >= -10) & (t <= 50)]
        fs, ts, S = spectrogram(x - x.mean(), fs=SR, nperseg=128, noverlap=112)
        a2.pcolormesh(ts - 10, fs, 10 * np.log10(S + 1e-20), shading="auto", cmap="magma",
                      vmin=np.percentile(10 * np.log10(S + 1e-20), 30), vmax=np.percentile(10 * np.log10(S + 1e-20), 99.5))
        a2.set_ylim(0, 25); a2.set_ylabel("Hz", fontsize=8); a2.tick_params(labelsize=7)
        a2.text(0.01, 0.92, f"{stas[kk]} Z  {d[kk]:.1f} km", transform=a2.transAxes, color="w", fontsize=8)
    fig.savefig(os.path.join(out, "fig", f"{r['id']}.png"))
    plt.close(fig)
    # spectrum of the 3 closest stations with SNR > 3: signal 0..20 s, for the group summary
    sp = []
    for kk in [k for k in np.argsort(d) if snr[k] > 3][:3]:
        x = data[kk][0][(t >= 0) & (t < 20.48)]; x = x - x.mean()
        a = np.abs(np.fft.rfft(x * np.hanning(len(x))))
        sp.append(a / a[(np.fft.rfftfreq(len(x), 1 / SR) > 1) & (np.fft.rfftfreq(len(x), 1 / SR) < 20)].sum())
    return r["id"], np.mean(sp, 0) if sp else None


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/data/wsd01/ak287/summit_eq_review")
    ap.add_argument("--procs", type=int, default=12); a = ap.parse_args()
    for s in ["wave", "fig"]:
        os.makedirs(os.path.join(a.out, s), exist_ok=True)
    f = os.path.join(a.out, "events.csv")
    E = pd.read_csv(f) if os.path.exists(f) else sample(a.out)
    with get_context("spawn").Pool(a.procs) as p:
        p.map(fetch_one, [(r, a.out) for r in E[["id", "tref"]].to_dict("records")], chunksize=1)
    C = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))["C"].drop_duplicates("id").set_index("id")
    E["tref_cat"] = E.catalog_id.map(C.tref)
    pk = picks_for(E)
    with get_context("spawn").Pool(a.procs) as p:
        R = p.map(plot_one, [(r, pk[pk.id == r["id"]], a.out) for r in E.to_dict("records")], chunksize=1)
    sp = {i: s for i, s in R if s is not None}
    fr = np.fft.rfftfreq(2048, 1 / SR)
    lo, hi = (fr >= 1) & (fr < 3), (fr >= 8) & (fr < 16)
    E["FI"] = E.id.map({i: np.log10(s[hi].mean() / s[lo].mean()) for i, s in sp.items()})   # frequency index
    E["has_fig"] = E.id.map(lambda i: os.path.exists(os.path.join(a.out, "fig", f"{i}.png")))
    E.to_csv(os.path.join(a.out, "events.csv"), index=False)
    np.save(os.path.join(a.out, "spectra.npy"), {g: np.array([sp[i] for i in E[E.group == g].id if i in sp]) for g in GROUPS},
            allow_pickle=True)
    print(E.groupby("group").agg(n=("id", "size"), figs=("has_fig", "sum"), FI=("FI", "median")))


if __name__ == "__main__":
    main()
