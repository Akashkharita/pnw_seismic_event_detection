"""Are the 2022-25 events v13 calls px (raw v3: su at RCS and LO2; reviewers: mostly su) a repeating source, such as one
chute or icefall firing again and again? The same 346 events as v13_probe / v13_tref. At LO2 and RCS, Z velocity
1-20 Hz from the station's own detection reference (LO2 peak - 25 s, as v13_tref "lo2"), the 60 s from 10 s before to
50 s after the onset; normalised cross-correlation of every pair within each era, max over lags +-5 s. Per event the
best partner CC; repeaters = best partner >= 0.7 at both stations. Then per era and v13 label (su / not su) the
repeater share and the size of the largest family (single linkage at 0.7).

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/trends/v13_repeat.py
Out: /data/wsd01/ak287/trends/v13_tref/wave.npz, data/trends/v13_repeat.txt / .json
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
D = "/data/wsd01/ak287/trends/v13_tref"
STA = ["UW.RCS", "UW.LO2"]
T_OFF, A, B, LAG, CC = 25, -10, 50, 5, 0.7


def cut_day(args):
    import scipy.signal as ss
    import relabel_stream as RS
    import event_net as EN
    day, rows = args
    out = []
    for ns in STA:
        try:
            raw = RS.read_station(ns, day)
        except Exception:
            continue
        for r in rows:
            t = RS.utc(pd.Timestamp(r["tlo2"]) - pd.Timedelta(T_OFF, "s"))
            try:
                s = EN.station_arrays(RS.window(raw, t - EN.PRE - 20, t + EN.POST + 20), t)
            except Exception:
                s = None
            if s is None:
                continue
            v = np.asarray(s[1][2], np.float64)
            v = ss.sosfiltfilt(ss.butter(4, [1, 20], "bandpass", fs=EN.FS, output="sos"), v)
            w = v[(EN.PRE + A - LAG) * EN.FS:(EN.PRE + B + LAG) * EN.FS]
            out.append((r["id"], ns, w.astype(np.float32)))
    return out


def xcorr_max(X, fs):
    """X (n, L + 2 lag): max normalised CC of every pair over lags +-LAG s (core of each trace vs shifted other)."""
    import torch
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    L = X.shape[1] - 2 * LAG * fs
    core = torch.tensor(X[:, LAG * fs:LAG * fs + L], device=dev)
    core = (core - core.mean(1, keepdim=True)); core = core / (core.norm(dim=1, keepdim=True) + 1e-12)
    full = torch.tensor(X, device=dev)
    best = torch.full((len(X), len(X)), -1.0, device=dev)
    for s in range(0, 2 * LAG * fs + 1, 2):
        w = full[:, s:s + L]; w = w - w.mean(1, keepdim=True); w = w / (w.norm(dim=1, keepdim=True) + 1e-12)
        best = torch.maximum(best, core @ w.T)
    best = torch.maximum(best, best.T)
    best.fill_diagonal_(-1)
    return best.cpu().numpy()


def main():
    import event_net as EN
    E = pd.read_csv(os.path.join(D, "events.csv"))
    f = os.path.join(D, "wave.npz")
    if not os.path.exists(f):
        jobs = [(d, g[["id", "tlo2"]].to_dict("records")) for d, g in E.groupby("day")]
        with Pool(8) as p:
            res = [x for xs in p.imap_unordered(cut_day, jobs) for x in xs]
        np.savez(f, ids=np.array([r[0] for r in res]), sta=np.array([r[1] for r in res]), X=np.stack([r[2] for r in res]))
    z = np.load(f)
    W = pd.DataFrame(dict(id=z["ids"], sta=z["sta"], k=np.arange(len(z["ids"]))))
    E["notsu"] = E.v13 != "su"
    T, out = [f"events {E.id.nunique()}; traces {len(W)}; repeat = best partner CC >= {CC} at both stations (lags +-{LAG} s)"], {}
    for e, g in E.groupby("era"):
        ids = [i for i in g.id if set(W.sta[W.id == i]) == set(STA)]
        best = {}
        for ns in STA:
            k = [int(W.k[(W.id == i) & (W.sta == ns)].iloc[0]) for i in ids]
            best[ns] = xcorr_max(z["X"][k], EN.FS)
        both = np.minimum(best["UW.RCS"], best["UW.LO2"])
        part = both.max(1)
        G = g.set_index("id").loc[ids]
        G["partner"] = part
        adj = both >= CC
        lab = -np.ones(len(ids), int); c = 0
        for i in range(len(ids)):                      # single-linkage families
            if lab[i] >= 0:
                continue
            st, lab[i] = [i], c
            while st:
                j = st.pop()
                for m in np.where(adj[j] & (lab < 0))[0]:
                    lab[m] = c; st.append(m)
            c += 1
        G["fam"] = lab
        fs = pd.Series(lab).value_counts()
        for name, h in [("v13 su", G[~G.notsu]), ("v13 px/eq", G[G.notsu])]:
            fam_n = h.fam.map(fs)
            o = dict(n=len(h), repeat=round(float((h.partner >= CC).mean()), 3), median_partner=round(float(h.partner.median()), 3),
                     in_family_ge3=round(float((fam_n >= 3).mean()), 3))
            out[f"{e} {name}"] = o
            T.append(f"  {e} {name:9s} n={o['n']:3d}  repeat share {o['repeat']:.2f}  median best CC {o['median_partner']:.2f}  in a family of >=3: {o['in_family_ge3']:.2f}")
        top = fs[fs >= 3]
        T.append(f"     {e} families of >= 3: {len(top)}, sizes {top.tolist()[:8]}; their v13 not-su share " +
                 f"{G.notsu[G.fam.isin(top.index)].mean():.2f}" if len(top) else f"     {e}: no family of >= 3")
    open(os.path.join(HERE, "..", "..", "data", "trends", "v13_repeat.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(HERE, "..", "..", "data", "trends", "v13_repeat.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
