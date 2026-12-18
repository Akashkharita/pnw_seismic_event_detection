"""Did RCS's sensor change at its 2021-22 repair in a way the metadata does not show? Spectral ratios on the same
PNSN earthquakes (a fixed reference): PNSN eq within 20 km of the summit, in the catalog with RCS, LO2 and STAR
members, 2016-25, up to N_HALF per half-year (seed 0). At each station the v13 input pipeline (response-corrected
velocity, 50 Hz; event_net.station_arrays) around tref = catalog t - 25 s; amplitude spectrum (Welch) of the event
(tref-5 .. +40 s) and the pre-event noise (tref-100 .. -30 s); per band the mean log10 amplitude where the band SNR
is >= 3. Per half-year the median station-pair difference (log10) per band. A step in RCS/LO2 and RCS/STAR in the
high bands at Sep 2022, with LO2/STAR flat, is a change at RCS.

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python src/trends/rcs_spectral.py
Out: /data/wsd01/ak287/trends/rcs_spectral.csv; data/trends/rcs_spectral.txt / .json
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
OUT = "/data/wsd01/ak287/trends/rcs_spectral.csv"
STA = ["UW.RCS", "UW.LO2", "UW.STAR"]
BANDS = [(1, 2), (2, 4), (4, 6), (6, 10), (10, 15), (15, 20)]
N_HALF, T_OFF = 60, 25


def one_day(args):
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
            t = RS.utc(pd.Timestamp(r["tcat"]) - pd.Timedelta(T_OFF, "s"))
            try:
                s = EN.station_arrays(RS.window(raw, t - EN.PRE - 20, t + EN.POST + 20), t)
            except Exception:
                s = None
            if s is None:
                continue
            z = np.asarray(s[1][2], np.float64) * s[2]
            fs, pre = EN.FS, EN.PRE
            seg = lambda a, b: z[(pre + a) * fs:(pre + b) * fs]
            f, Pe = ss.welch(seg(-5, 40), fs=fs, nperseg=256)
            _, Pn = ss.welch(seg(-100, -30), fs=fs, nperseg=256)
            d = dict(id=r["id"], station=ns, day=day)
            for a, b in BANDS:
                m = (f >= a) & (f < b)
                ae, an = np.sqrt(Pe[m].mean()), np.sqrt(Pn[m].mean())
                d[f"{a}-{b}"] = float(np.log10(ae)) if ae >= 3 * an else np.nan
            out.append(d)
    return out


def main():
    if not os.path.exists(OUT):
        p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "dist", "cat_id", "year"])
        p = p[(p.etype == "eq") & (p.dist <= 20) & p.cat_id.notna() & p.year.between(2016, 2025)].drop_duplicates("evid")
        ev = pd.read_csv(os.path.join(HERE, "..", "..", "data", "catalog_v2", "events.csv"), usecols=["event_id", "t", "stations"])
        ev["cat_id"] = "v2_" + ev.event_id.astype(str)
        p = p.merge(ev[["cat_id", "t", "stations"]].rename(columns={"t": "tcat"}), on="cat_id", suffixes=("", "_c"))
        p = p[p.stations.fillna("").map(lambda s: all(x in s.split(",") for x in STA))]
        tt = pd.to_datetime(p.t, utc=True, format="ISO8601")
        p["half"] = tt.dt.year.astype(str) + np.where(tt.dt.month <= 6, "H1", "H2")
        p = p.groupby("half", group_keys=False).apply(lambda g: g.sample(min(N_HALF, len(g)), random_state=0))
        p["day"] = pd.to_datetime(p.tcat, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
        p = p.rename(columns={"cat_id": "id"})
        jobs = [(d, g[["id", "tcat"]].to_dict("records")) for d, g in p.groupby("day")]
        with Pool(8) as pool:
            R = pd.DataFrame([x for xs in pool.imap_unordered(one_day, jobs) for x in xs])
        R = R.merge(p[["id", "half"]], on="id")
        R.to_csv(OUT, index=False)
    R = pd.read_csv(OUT)
    bands = [f"{a}-{b}" for a, b in BANDS]
    W = {ns: R[R.station == ns].set_index("id")[bands] for ns in STA}
    half = R.drop_duplicates("id").set_index("id").half
    T, out = [f"PNSN eq with RCS, LO2 and STAR: {R.id.nunique()}; median log10 amplitude ratio per band (bands with SNR >= 3 at both)"], {}
    for a, b in [("UW.RCS", "UW.LO2"), ("UW.RCS", "UW.STAR"), ("UW.LO2", "UW.STAR")]:
        D = (W[a] - W[b]).join(half)
        T.append(f"\n{a[3:]}/{b[3:]}  " + "  ".join(f"{x:>7s}" for x in bands) + "   n")
        out[f"{a[3:]}/{b[3:]}"] = {}
        for h, g in D.groupby("half"):
            med = g[bands].median()
            out[f"{a[3:]}/{b[3:]}"][h] = med.round(3).to_dict()
            T.append(f"  {h}  " + "  ".join(f"{v:+7.2f}" for v in med) + f"   {len(g)}")
        pre, post = D[D.half < "2021H2"], D[D.half >= "2022H2"]
        T.append(f"  2016-21H1 -> 2022H2-25 change: " + "  ".join(f"{post[x].median() - pre[x].median():+7.2f}" for x in bands))
    open(os.path.join(HERE, "..", "..", "data", "trends", "rcs_spectral.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(HERE, "..", "..", "data", "trends", "rcs_spectral.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
