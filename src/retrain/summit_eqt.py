"""EQTransformer on the summit review events (summit_eq_review.py): per station, the maximum detection, P and S
probability and their times in PNSN origin -5 .. +40 s, for the pretrained weights original, pnw and volpick.

    ~/miniconda3/envs/seisbench-310/bin/python src/retrain/summit_eqt.py --out /data/wsd01/ak287/summit_eq_review
Out: eqt.csv (event x station x weights), eqt_summary.txt
"""
import os, argparse
import numpy as np, pandas as pd

SR, PRE = 100, 60
WEIGHTS = ["original", "pnw", "volpick"]


def main():
    import obspy, torch
    import seisbench.models as sbm
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default="/data/wsd01/ak287/summit_eq_review"); a = ap.parse_args()
    E = pd.read_csv(os.path.join(a.out, "events.csv"))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    rows = []
    for w in WEIGHTS:
        m = sbm.EQTransformer.from_pretrained(w).to(dev).eval()
        for r in E.itertuples():
            z = np.load(os.path.join(a.out, "wave", f"{r.id}.npz"))
            t0 = obspy.UTCDateTime(str(z["t0"]))
            for x, s in zip(z["data"], z["stations"]):
                net, sta = str(s).split(".")
                st = obspy.Stream([obspy.Trace(x[k].astype(np.float64), header=dict(network=net, station=sta, channel="HH" + c,
                                   sampling_rate=SR, starttime=t0)) for k, c in enumerate("ZNE") if np.abs(x[k]).max() > 0])
                ann = m.annotate(st)
                d = dict(id=r.id, group=r.group, station=str(s), weights=w, n_comp=len(st))
                for ph in ["Detection", "P", "S"]:
                    tr = ann.select(channel=f"*_{ph}")
                    if not len(tr):
                        d[ph], d[ph + "_t"] = 0.0, np.nan; continue
                    tr = tr[0]
                    tt = tr.times() + (tr.stats.starttime - t0) - PRE
                    k = (tt >= -5) & (tt <= 40)
                    i = np.argmax(tr.data[k]) if k.any() else None
                    d[ph], d[ph + "_t"] = (float(tr.data[k][i]), float(tt[k][i])) if i is not None else (0.0, np.nan)
                rows.append(d)
        print(w, len(rows), flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(a.out, "eqt.csv"), index=False)
    # per event: mean of station maxima, share of stations >= 0.3, median S-P where both >= 0.3
    R["sp"] = np.where((R.P >= 0.3) & (R.S >= 0.3), R.S_t - R.P_t, np.nan)
    ev = R.groupby(["weights", "group", "id"]).agg(P=("P", "mean"), S=("S", "mean"), det=("Detection", "mean"),
                                                    fP=("P", lambda v: (v >= 0.3).mean()), fS=("S", lambda v: (v >= 0.3).mean()),
                                                    fdet=("Detection", lambda v: (v >= 0.5).mean()), sp=("sp", "median"))
    ev["any_pick"] = (ev.fP > 0) | (ev.fS > 0)
    out = ev.groupby(["weights", "group"]).median().round(2).assign(
        events_with_P=ev.groupby(["weights", "group"]).fP.apply(lambda v: (v > 0).mean()).round(2),
        events_with_S=ev.groupby(["weights", "group"]).fS.apply(lambda v: (v > 0).mean()).round(2)).drop(columns="any_pick")
    s = "per event: mean station max prob (P, S, det), share of stations >= 0.3 (det >= 0.5), median S-P; group medians\n" + out.to_string()
    open(os.path.join(a.out, "eqt_summary.txt"), "w").write(s + "\n"); print(s)


if __name__ == "__main__":
    main()
