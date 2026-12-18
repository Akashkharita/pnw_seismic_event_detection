"""Does the 2022 su step survive without the network association and the v13 relabel? Counts straight from the
per-station detections (data/detection_gpu, one GPU re-run of the detector for all years), on usable RCS + LO2 days:
  single:  su detections per day at RCS and at LO2 alone, all and with snr >= 10,
  pair:    LO2 detections with an RCS detection whose peak is within +-DT s (one RCS detection used once), labelled by
           the two detector classes: both su, either su, and all classes; for LO2 snr >= 0, 5 and 10 (a size cut that
           does not use the catalog).
Per year, the 2022-25 / 2018-21 and 2022-25 / 2020-21 ratios and the 15-year factor (old_trend.factor).

  ~/miniconda3/envs/surface/bin/python src/trends/pair_raw.py
Out: data/trends/pair_raw.txt / .json; /data/wsd01/ak287/trends/pair_raw.parquet (matched pairs, cache)
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from decline_when import usable_days

DET = os.path.join(HERE, "..", "..", "data", "detection_gpu")
CACHE = "/data/wsd01/ak287/trends/pair_raw.parquet"
DT = 20.0
SNR = [0, 5, 10]


def read(ns, day):
    f = os.path.join(DET, str(day.year), f"{ns}_{day:%Y%m%d}_0000_{day:%Y%m%d}_2359_events.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 50:
        return None
    d = pd.read_csv(f, usecols=["class", "max_prob", "peak_time", "snr"])
    d["t"] = pd.to_datetime(d.peak_time, utc=True).astype("int64") / 1e9
    return d.sort_values("t").reset_index(drop=True)


def one(day):
    a, b = read("UW.LO2", day), read("UW.RCS", day)
    if a is None or b is None:
        return None
    single = dict(day=day, rcs_su=int((b["class"] == "su").sum()), rcs_su10=int(((b["class"] == "su") & (b.snr >= 10)).sum()),
                  lo2_su=int((a["class"] == "su").sum()), lo2_su10=int(((a["class"] == "su") & (a.snr >= 10)).sum()),
                  rcs_n=len(b), lo2_n=len(a))
    rows, used = [], np.zeros(len(b), bool)
    bt = b.t.to_numpy()
    for r in a.itertuples():                       # greedy nearest match, LO2 in time order
        i = np.searchsorted(bt, r.t)
        c = [j for j in (i - 1, i) if 0 <= j < len(bt) and not used[j] and abs(bt[j] - r.t) <= DT]
        if not c:
            continue
        j = min(c, key=lambda j: abs(bt[j] - r.t)); used[j] = True
        rows.append((day, r.t, r._1, b["class"].iat[j], r.snr, b.snr.iat[j], r.max_prob, b.max_prob.iat[j]))
    return single, rows


def main():
    days = usable_days()
    days = days[days.year <= 2025]
    if not os.path.exists(CACHE):
        with Pool(24) as p:
            res = [x for x in p.imap(one, list(days), chunksize=20) if x is not None]
        S = pd.DataFrame([x[0] for x in res])
        P = pd.DataFrame([r for x in res for r in x[1]], columns=["day", "t", "c_lo2", "c_rcs", "snr_lo2", "snr_rcs", "p_lo2", "p_rcs"])
        P.to_parquet(CACHE, index=False); S.to_parquet(CACHE.replace(".parquet", "_single.parquet"), index=False)
    P = pd.read_parquet(CACHE); S = pd.read_parquet(CACHE.replace(".parquet", "_single.parquet"))
    S["year"] = pd.to_datetime(S.day).dt.year; P["year"] = pd.to_datetime(P.day).dt.year
    nd = S.groupby("year").size()
    yrs = [y for y in range(2010, 2026) if nd.get(y, 0) >= 60]
    T, out = [f"usable RCS+LO2 days with both detection files: {len(S)}; matched pairs (+-{DT:.0f} s): {len(P)}"], {}

    def summary(name, per_year):
        r = {y: round(float(per_year.get(y, 0) / nd[y]), 3) for y in yrs}
        m = lambda a, b: np.mean([r[y] for y in range(a, b + 1) if y in r])
        f = factor(r)
        o = dict(rate=r, f=f, step_1821=round(m(2022, 2025) / m(2018, 2021), 2), step_2021=round(m(2022, 2025) / m(2020, 2021), 2),
                 no2025=factor({y: v for y, v in r.items() if y < 2025}))
        out[name] = o
        T.append(f"  {name:22s} x{f['f']} [{f['lo']}-{f['hi']}] | 2022-25 / 2018-21 x{o['step_1821']} | / 2020-21 x{o['step_2021']}   "
                 + " ".join(f"{y % 100:02d}:{v}" for y, v in r.items()))

    T.append("\n1. single station, per usable day: 15-year factor | steps | yearly")
    for c in ["rcs_su", "rcs_su10", "lo2_su", "lo2_su10", "rcs_n", "lo2_n"]:
        summary(c, S.groupby("year")[c].sum())
    T.append("\n2. RCS+LO2 matched detections, per usable day")
    for s in SNR:
        q = P[P.snr_lo2 >= s]
        T.append(f" LO2 snr >= {s}:")
        summary(f"snr{s} both_su", q[(q.c_lo2 == "su") & (q.c_rcs == "su")].groupby("year").size())
        summary(f"snr{s} either_su", q[(q.c_lo2 == "su") | (q.c_rcs == "su")].groupby("year").size())
        summary(f"snr{s} all", q.groupby("year").size())
        sh = {y: round(float(((g.c_lo2 == "su") & (g.c_rcs == "su")).mean()), 3) for y, g in q.groupby("year") if y in yrs}
        out[f"snr{s} both_su share"] = sh
        T.append("    both-su share: " + " ".join(f"{y % 100:02d}:{v}" for y, v in sh.items()))
    open(os.path.join(TR, "pair_raw.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "pair_raw.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
