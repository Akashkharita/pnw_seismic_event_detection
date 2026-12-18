"""15-year su trend from seven long-running stations with station-epoch fixed effects (TODO of 19 Nov, "option 2").
RCS + LO2 alone looked fragile; more stations help only if their sensor changes are absorbed.

Counts come straight from the per-station detector output (data/detection_gpu: one GPU run of the detector for all
years; the station's own class and SNR), so neither the network association nor the v13 relabel enters (C35-C36: the
2022 catalog step was made downstream of the detector).
  stations  UW.RCS, UW.LO2, UW.FMW, UW.RER, UW.LON, UW.RCM, CC.OBSR
  epochs    a new epoch at each vertical-sensor change in the FDSN metadata (EPOCH_BREAKS)
  days      station_days usable and not bad; LO2 also not on its noisy 1-2 Hz days (lo2_noisy_days, > 5 dB; C46)
  count     detections of class c with SNR >= cut (cuts SNRS; SNR > 1e4 = bad noise window, dropped) per station-day
  model     Poisson on station-epoch x year x month cells, log rate = station-epoch + year + month, days as weight
            (sklearn PoissonRegressor, no penalty)
  result    year effects as factors relative to 2010-13; 15-year factor exp(15 x slope of the year effects); 95% CI from
            a bootstrap of calendar months (all cells of a year-month together, NB)
Checks
  control   eq: our eq year effects against PNSN earthquakes M >= 1 within 30 km of the summit (same factor)
  season    su month effects (a seasonal cycle should survive)
  leave-1   leave one station out; and OBSR / RCS variants (OBSR epochs from undocumented "Velocity Sensor" changes;
            RCS outage of 2022 as a break)
  ~/miniconda3/envs/surface/bin/python src/trends/seven_station_trend.py
Out: data/trends/seven_station.txt / .json; /data/wsd01/ak287/trends/seven_station_days.parquet (cache)
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.linear_model import PoissonRegressor

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR

REPO = os.path.join(HERE, "..", "..")
DET = os.path.join(REPO, "data", "detection_gpu")
CACHE = "/data/wsd01/ak287/trends/seven_station_days.parquet"
STATIONS = ["UW.RCS", "UW.LO2", "UW.FMW", "UW.RER", "UW.LON", "UW.RCM", "CC.OBSR"]
EPOCH_BREAKS = {"UW.FMW": ["2018-10-12"], "UW.LON": ["2011-08-26", "2019-06-19"], "UW.RCM": ["2014-08-19", "2018-09-19"],
                "UW.RER": ["2012-12-10", "2022-09-20"], "CC.OBSR": ["2016-09-13", "2024-07-24"], "UW.RCS": [], "UW.LO2": []}
VARIANTS = {"OBSR no breaks": {"CC.OBSR": []}, "RCS break 2022-10": {"UW.RCS": ["2022-10-01"]}}
SNRS = [3, 5, 10]
CLS = ["su", "eq", "px"]
YEARS = range(2010, 2026)
NB, SEED, PNSN_KM, PNSN_M = 300, 0, 30.0, 1.0


def _day(a):
    ns, day = a
    f = os.path.join(DET, day[:4], f"{ns}_{day.replace('-', '')}_0000_{day.replace('-', '')}_2359_events.csv")
    row = dict(ns=ns, day=day)
    if os.path.exists(f) and os.path.getsize(f) > 50:
        d = pd.read_csv(f, usecols=["class", "snr"]); d = d[d.snr <= 1e4]
        for c in CLS:
            for s in SNRS:
                row[f"{c}_{s}"] = int(((d["class"] == c) & (d.snr >= s)).sum())
    return row


def station_days():
    if os.path.exists(CACHE):
        return pd.read_parquet(CACHE)
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"))
    sd["ns"] = sd.net + "." + sd.sta
    sd = sd[sd.ns.isin(STATIONS) & sd.usable & ~sd.bad & (sd.day < "2026-01-01")]
    noisy = set(pd.read_csv(os.path.join(TR, "..", "station_qc", "lo2_noisy_days.csv")).query("above_db > 5").day)
    sd = sd[~((sd.ns == "UW.LO2") & sd.day.isin(noisy))]
    with Pool(16) as pool:
        X = pd.DataFrame(pool.map(_day, list(zip(sd.ns, sd.day)), chunksize=200))
    X = X.dropna().reset_index(drop=True)                          # usable days without a detection file are dropped
    X.to_parquet(CACHE, index=False)
    return X


def cells(X, col, breaks):
    t = pd.to_datetime(X.day)
    ep = np.zeros(len(X), int)
    for ns, bs in breaks.items():
        m = (X.ns == ns).to_numpy()
        for b in bs:
            ep[m & (t >= b).to_numpy()] += 1
    C = pd.DataFrame(dict(se=X.ns + "#" + pd.Series(ep).astype(str), year=t.dt.year, month=t.dt.month, ym=t.dt.strftime("%Y-%m"), n=X[col], d=1))
    return C.groupby(["se", "year", "month", "ym"], as_index=False)[["n", "d"]].sum()


def fit(C):
    X = pd.get_dummies(C[["se"]].astype(str)).join(pd.get_dummies(C.year.astype(str), prefix="y")).join(pd.get_dummies(C.month.astype(str), prefix="m"))
    X = X.drop(columns=["y_2010", "m_1"]).astype(float)
    m = PoissonRegressor(alpha=0, max_iter=3000, tol=1e-8).fit(X, C.n / C.d, sample_weight=C.d)
    co = dict(zip(X.columns, m.coef_))
    ye = np.array([0.0] + [co.get(f"y_{y}", np.nan) for y in YEARS if y > 2010])
    me = np.array([0.0] + [co.get(f"m_{k}", np.nan) for k in range(2, 13)])
    return ye, me


def summary(ye):
    yrs = np.array(list(YEARS)); ok = np.isfinite(ye)
    base = ye[:4][np.isfinite(ye[:4])].mean()
    return dict(slope15=float(np.exp(15 * np.polyfit(yrs[ok], ye[ok], 1)[0])),
                late_vs_early=float(np.exp(ye[-4:].mean() - base)), yearly=np.exp(ye - base))


def run(C, rng, nb=NB):
    ye, me = fit(C); s = summary(ye)
    yms = C.ym.unique(); idx = {k: g.index.to_numpy() for k, g in C.groupby("ym")}
    B = []
    for _ in range(nb):
        pick = rng.choice(yms, len(yms))
        Cb = C.loc[np.concatenate([idx[k] for k in pick])].reset_index(drop=True)
        try:
            B.append(summary(fit(Cb)[0]))
        except Exception:
            continue
    ci = lambda k: np.round(np.nanpercentile([b[k] for b in B], [2.5, 97.5], axis=0), 3).tolist()
    return dict(f15=round(s["slope15"], 3), f15_ci=ci("slope15"), late_vs_early=round(s["late_vs_early"], 3), late_ci=ci("late_vs_early"),
                yearly={y: round(float(v), 3) for y, v in zip(YEARS, s["yearly"])}, yearly_ci=dict(zip(YEARS, np.array(ci("yearly")).T.round(3).tolist())),
                month=np.round(np.exp(me - me.mean()), 3).tolist())


def pnsn_control():
    P = pd.read_csv(os.path.join(REPO, "data", "label_rules", "pnsn_eq_100km.csv"))
    la, lo = np.radians(P.latitude), np.radians(P.longitude)
    d = 6371 * np.hypot(la - np.radians(46.8528), (lo - np.radians(-121.7604)) * np.cos(np.radians(46.85)))
    t = pd.to_datetime(P.time, utc=True, format="ISO8601")
    P = P[(d <= PNSN_KM) & (P.mag >= PNSN_M) & (t.dt.year <= 2025)]
    n = pd.to_datetime(P.time, utc=True, format="ISO8601").dt.year.value_counts().reindex(list(YEARS), fill_value=0)
    ye = np.log(n.to_numpy() + 0.5)
    return dict(summary(ye), counts=n.to_dict())


def main():
    rng = np.random.default_rng(SEED)
    X = station_days()
    T, out = [], {}
    cov = X.assign(y=X.day.str[:4]).groupby(["ns", "y"]).size().unstack(fill_value=0)
    T.append("usable station-days per year\n" + cov.to_string())
    out["coverage"] = cov.to_dict()
    for c in ["su", "eq"]:
        for s in SNRS:
            r = run(cells(X, f"{c}_{s}", EPOCH_BREAKS), rng)
            out[f"{c}_{s}"] = r
            T.append(f"\n{c} snr >= {s}: 15-yr factor {r['f15']} {r['f15_ci']}; 2022-25 / 2010-13 {r['late_vs_early']} {r['late_ci']}\n"
                     f"  yearly {r['yearly']}\n  month {r['month']}")
            print(T[-1], flush=True)
    pc = pnsn_control()
    out["pnsn_eq"] = dict(f15=round(pc["slope15"], 3), late_vs_early=round(pc["late_vs_early"], 3), counts=pc["counts"])
    T.append(f"\nPNSN eq M >= {PNSN_M} within {PNSN_KM} km: 15-yr factor {out['pnsn_eq']['f15']}; 2022-25 / 2010-13 "
             f"{out['pnsn_eq']['late_vs_early']}; counts {pc['counts']}")
    print(T[-1], flush=True)

    # robustness on su, middle cut
    col = "su_5"; out["robust"] = {}
    for ns in STATIONS:
        r = run(cells(X[X.ns != ns].reset_index(drop=True), col, EPOCH_BREAKS), rng, nb=100)
        out["robust"][f"without {ns}"] = {k: r[k] for k in ["f15", "f15_ci", "late_vs_early", "late_ci"]}
    for name, v in VARIANTS.items():
        r = run(cells(X, col, {**EPOCH_BREAKS, **v}), rng, nb=100)
        out["robust"][name] = {k: r[k] for k in ["f15", "f15_ci", "late_vs_early", "late_ci"]}
    T.append("\nrobustness (su snr >= 5): " + "\n  ".join([""] + [f"{k}: {v}" for k, v in out["robust"].items()]))
    print(T[-1], flush=True)
    open(os.path.join(TR, "seven_station.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "seven_station.json"), "w"), indent=1, default=str)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
