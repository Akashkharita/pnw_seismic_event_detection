"""Ask v13 which part of its input makes it call the 2022-25 RCS + LO2 events px rather than su. The 400 random
counted events per era of v13_bury.py (cut.npz, original traces), at RCS and LO2. As event_net.qxn_event: the windows
at STARTS, Prep (detrend, taper, 1-20 Hz, std, PSD spectrogram, min-max over the whole window), the most event-like
window. On that window's spectrogram, occlusion: one frequency band (or one time block) at a time set to 0 (the
min-max floor, i.e. no energy there), and v13 re-run. Also where the spectrogram peaks (frequency, time): the input is
a LINEAR PSD scaled to [0, 1], so v13 mostly sees the loudest time-frequency spot.
Per era and station: the pair su share after each mask (sum over the two stations' probabilities), the mean change in
p_su and p_px, and the distribution of the peak frequency. A band whose masking closes the era gap is what v13 reads
differently after 2022.

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/trends/v13_occlude.py
Out: /data/wsd01/ak287/trends/v13_bury/occlude.csv; data/trends/v13_occlude.txt / .json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain")); sys.path.insert(0, os.path.join(HERE, ".."))
D = "/data/wsd01/ak287/trends/v13_bury"
BANDS = [(1, 2), (2, 3), (3, 4), (4, 6), (6, 8), (8, 12), (12, 20)]
TBLK = 6                                             # spectrogram frames per time block (~15 s)


def main():
    import torch
    import relabel_stream as RS
    from event_net import load_qxn, PRE, FS, STARTS
    from train import WIN, CLS
    E = pd.read_csv(os.path.join(D, "events.csv"))
    z = np.load(os.path.join(D, "cut.npz"))
    C = pd.DataFrame(dict(id=z["ids"], sta=z["sta"], kind=z["kind"], k=np.arange(len(z["ids"]))))
    C = C[C.kind == "ev"].merge(E[["id", "era"]], on="id")
    m, prep = load_qxn(RS.QXN)["v13"]
    dev = next(m.parameters()).device
    freqs = np.fft.rfftfreq(256, 1 / FS)
    st = [int((PRE + s) * FS) for s in STARTS]
    rows = []
    with torch.no_grad():
        for r in C.itertuples():
            x = z["X"][r.k].astype(np.float32)
            x = x / (np.abs(x).max() + 1e-30)
            v = torch.zeros((len(st), 3, WIN), device=dev)
            for j, s in enumerate(st):
                v[j, 2] = torch.tensor(x[s:s + WIN], device=dev)
            S = prep(v)                                                    # (n_start, 3, F, T)
            q = torch.softmax(m(S), -1).cpu().numpy()
            b = int((1 - q[:, CLS.index("no")]).argmax())
            Sb = S[b:b + 1]
            masks = [("none", None, None)] + [(f"f{a}-{c}", (freqs >= a) & (freqs < c), None) for a, c in BANDS]
            nT = Sb.shape[-1]
            masks += [(f"t{i * TBLK}", None, (i * TBLK, min(nT, (i + 1) * TBLK))) for i in range((nT + TBLK - 1) // TBLK)]
            batch = []
            for name, fm, tm in masks:
                y = Sb.clone()
                if fm is not None:
                    y[..., torch.tensor(fm, device=dev), :] = 0
                if tm is not None:
                    y[..., tm[0]:tm[1]] = 0
                batch.append(y)
            p = torch.softmax(m(torch.cat(batch)), -1).cpu().numpy()
            z2 = Sb[0, 2].cpu().numpy()
            fi, ti = np.unravel_index(z2.argmax(), z2.shape)
            for (name, _, _), pp in zip(masks, p):
                rows.append(dict(id=r.id, station=r.sta, era=r.era, mask=name, win=STARTS[b], peak_f=float(freqs[fi]), peak_t=int(ti),
                                 **{f"p_{c}": float(pp[i]) for i, c in enumerate(CLS)}))
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(D, "occlude.csv"), index=False)
    P = ["p_eq", "p_px", "p_su"]
    base = R[R["mask"] == "none"].set_index(["id", "station"])
    T, out = [f"traces {len(base)}"], {}
    T.append("\npeak of the v13 input spectrogram (most event-like window): median frequency [share < 3 Hz], by station and era")
    for (ns, e), g in base.groupby(["station", "era"]):
        T.append(f"  {ns} {e}: {g.peak_f.median():.2f} Hz [{(g.peak_f < 3).mean():.2f}]  window start {g.win.median():+.0f} s")
        out[f"peak {ns} {e}"] = dict(f=float(g.peak_f.median()), lt3=float((g.peak_f < 3).mean()))
    T.append("su share by peak frequency of the LO2 input (all events), 2018-21 | 2022-25")
    b2 = base.reset_index()
    b2["su"] = b2[P].to_numpy().argmax(1) == 2
    b2["fb"] = pd.cut(b2.peak_f, [0, 2, 3, 4, 6, 25])
    for (ns, fb), g in b2.groupby(["station", "fb"], observed=True):
        T.append(f"  {ns} {fb}: " + " | ".join(f"{h.su.mean():.2f} (n={len(h)})" for e, h in g.groupby("era")))
    T.append("\npair su share after each mask (sum over RCS + LO2), 2018-21 | 2022-25 | gap; and mean change in own p_su, p_px")
    for mk, g in R.groupby("mask", sort=False):
        s = g.groupby(["id", "era"])[P].sum()
        n2 = g.groupby(["id", "era"]).station.nunique() == 2
        s = s[n2].reset_index()
        s["su"] = s[P].to_numpy().argmax(1) == 2
        sh = s.groupby("era").su.mean()
        d = g.set_index(["id", "station"])[P] - base[P]
        d = d.join(base[["era"]])
        dd = d.groupby("era")[["p_su", "p_px"]].mean()
        out[mk] = dict(pair_su=sh.round(3).to_dict(), d=dd.round(3).to_dict())
        T.append(f"  {mk:7s} {sh.get('2018-21', np.nan):.3f} | {sh.get('2022-25', np.nan):.3f} | {sh.get('2018-21', 0) - sh.get('2022-25', 0):+.3f}   "
                 + "  ".join(f"{e}: dsu {dd.loc[e, 'p_su']:+.3f} dpx {dd.loc[e, 'p_px']:+.3f}" for e in dd.index))
    open(os.path.join(HERE, "..", "..", "data", "trends", "v13_occlude.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(HERE, "..", "..", "data", "trends", "v13_occlude.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
