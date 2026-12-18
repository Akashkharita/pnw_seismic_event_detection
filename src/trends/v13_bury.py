"""Causal test of an SNR shortcut: does v13 call 2022-25 events su less often because they arrive with a higher SNR?
400 counted RCS + LO2 events per era (events.csv, random, drift_review.events), at RCS and LO2. Real station noise:
a 280 s window 30 min before each 2018-21 event at the same station (the v13 input pipeline, velocity). SNR as v13
measures it (event_net.qxn_event: peak 2 s RMS of Z 1-20 Hz in tref-20 .. +60 s over the median in tref-100 .. -30 s).
  orig:     v13 as in production,
  post_bur: each 2022-25 event buried in 2018-21 noise to the 2018-21 SNR at the same quantile of the station's SNR
            distribution (only ever lowered),
  pre_bur:  each 2018-21 event buried by the same dB drops as the 2022-25 events got (a random draw), the control for
            what burial alone does.
If post_bur brings the 2022-25 su share back to the 2018-21 level (orig) by more than pre_bur raises 2018-21 above
it, the era gap is the SNR shift.

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/trends/v13_bury.py
Out: /data/wsd01/ak287/trends/v13_bury/{cut.npz, rows.csv}; data/trends/v13_bury.txt / .json
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
D = "/data/wsd01/ak287/trends/v13_bury"
STA = ["UW.RCS", "UW.LO2"]
T_OFF, NOISE_BACK = 25, 1800


def cut_day(args):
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
            t = RS.utc(pd.Timestamp(r["tcat"]) - pd.Timedelta(T_OFF, "s"))
            for kind, tt in [("ev", t)] + ([("noise", t - NOISE_BACK)] if r["era"] == "2018-21" else []):
                try:
                    s = EN.station_arrays(RS.window(raw, tt - EN.PRE - 20, tt + EN.POST + 20), tt)
                except Exception:
                    s = None
                if s is not None and np.abs(s[1][2]).max() > 0:
                    out.append((r["id"], ns, kind, (np.asarray(s[1][2], np.float64) * s[2]).astype(np.float32)))
    return out


def snr_parts(z, fs, pre):
    """(peak 2 s RMS in tref-20..+60, median 2 s RMS in tref-100..-30) of Z 1-20 Hz, as event_net.qxn_event."""
    import scipy.signal as ss
    from scipy.ndimage import uniform_filter1d
    e2 = ss.sosfiltfilt(ss.butter(4, [1, 20], "bandpass", fs=fs, output="sos"), z) ** 2
    rms = np.sqrt(np.maximum(uniform_filter1d(e2, 2 * fs), 0))
    return rms[(pre - 20) * fs:(pre + 60) * fs].max(), np.median(rms[(pre - 100) * fs:(pre - 30) * fs]) + 1e-30


def bury(z, n, target_db, fs, pre):
    """z buried in noise trace n so its SNR becomes target_db (never raised)."""
    pk, nz = snr_parts(z, fs, pre)
    _, nn = snr_parts(n, fs, pre)
    want = pk / 10 ** (target_db / 20)
    if want <= nz:
        return z, 20 * np.log10(pk / nz)
    k = np.sqrt(want ** 2 - nz ** 2) / nn
    return z + k * n, target_db


def main():
    import relabel_stream as RS
    import event_net as EN
    from event_net import qxn_event, load_qxn
    E = pd.read_csv(os.path.join(D, "events.csv"))
    f = os.path.join(D, "cut.npz")
    if not os.path.exists(f):
        jobs = [(d, g[["id", "tcat", "era"]].to_dict("records")) for d, g in E.groupby("day")]
        with Pool(8) as p:
            res = [x for xs in p.imap_unordered(cut_day, jobs) for x in xs]
        np.savez(f, ids=np.array([r[0] for r in res]), sta=np.array([r[1] for r in res]), kind=np.array([r[2] for r in res]),
                 X=np.stack([r[3] for r in res]))
    z = np.load(f)
    C = pd.DataFrame(dict(id=z["ids"], sta=z["sta"], kind=z["kind"], k=np.arange(len(z["ids"])))).merge(E[["id", "era"]], on="id")
    fs, pre = EN.FS, EN.PRE
    ev = C[C.kind == "ev"].copy()
    ev["snr"] = [20 * np.log10(np.divide(*snr_parts(z["X"][k].astype(np.float64), fs, pre))) for k in ev.k]
    rng = np.random.default_rng(0)
    variants = {}                                    # (id, sta, variant) -> trace
    drops = {ns: [] for ns in STA}
    for ns in STA:
        a, b = ev[(ev.sta == ns) & (ev.era == "2018-21")], ev[(ev.sta == ns) & (ev.era == "2022-25")]
        noise = C[(C.sta == ns) & (C.kind == "noise")].k.to_numpy()
        q = b.snr.rank(pct=True).to_numpy()
        tgt = np.quantile(a.snr, np.clip(q, 0, 1))
        for (_, r), t in zip(b.iterrows(), tgt):
            x = z["X"][r.k].astype(np.float64)
            y, got = bury(x, z["X"][rng.choice(noise)].astype(np.float64), t, fs, pre)
            variants[(r.id, ns, "post_bur")] = y
            drops[ns].append(r.snr - got)
        for _, r in a.iterrows():
            x = z["X"][r.k].astype(np.float64)
            d = rng.choice(drops[ns])
            y, _ = bury(x, z["X"][rng.choice(noise)].astype(np.float64), r.snr - d, fs, pre)
            variants[(r.id, ns, "pre_bur")] = y
        for _, r in pd.concat([a, b]).iterrows():
            variants[(r.id, ns, "orig")] = z["X"][r.k].astype(np.float64)
    ms = load_qxn(RS.QXN)
    rows = []
    for (i, ns, v), x in variants.items():
        m = np.abs(x).max()
        vel = np.zeros((1, 3, len(x)), np.float32); vel[0, 2] = x / (m + 1e-30)
        for q in qxn_event(i, dict(vel=vel, amp=np.array([m]), stations=np.array([ns])), ms):
            q.update(variant=v); rows.append(q)
    R = pd.DataFrame(rows).merge(E[["id", "era", "label"]], on="id")
    R.to_csv(os.path.join(D, "rows.csv"), index=False)
    R = R[R.model == "v13"]
    P = ["p_eq", "p_px", "p_su"]
    T = [f"events with both stations: " + ", ".join(f"{e} {g.id.nunique()}" for e, g in R[R.variant == "orig"].groupby("era")),
         "median snr_db (v13 measure) per station and era, orig: " + "; ".join(
             f"{ns} {e} {g.snr_db.median():.1f}" for (ns, e), g in R[R.variant == "orig"].groupby(["station", "era"])),
         "median dB lowered for 2022-25: " + "; ".join(f"{ns} {np.median(d):.1f}" for ns, d in drops.items())]
    out = {}
    T.append("\npair su share (sum over RCS + LO2), by era and variant; own su votes")
    for (e, v), g in R.groupby(["era", "variant"]):
        s = g.groupby("id")[P].sum()
        both = g.groupby("id").station.nunique() == 2
        s = s[both]
        su = float((s.to_numpy().argmax(1) == 2).mean())
        own = {ns: round(float((h[P].to_numpy().argmax(1) == 2).mean()), 3) for ns, h in g.groupby("station")}
        sn = {ns: round(float(h.snr_db.median()), 1) for ns, h in g.groupby("station")}
        out[f"{e} {v}"] = dict(n=int(len(s)), pair_su=round(su, 3), own=own, snr=sn)
        T.append(f"  {e} {v:8s} n={len(s):3d}  pair su {su:.3f}   own su " + "  ".join(f"{k} {x:.2f}" for k, x in own.items())
                 + "   snr " + "  ".join(f"{k} {x}" for k, x in sn.items()))
    open(os.path.join(HERE, "..", "..", "data", "trends", "v13_bury.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(HERE, "..", "..", "data", "trends", "v13_bury.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
