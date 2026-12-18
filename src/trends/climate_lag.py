"""Slow weather drivers: does a hot summer (more melt) raise the surface-event rate in the months and years after it?
climate_clean.py tested days; here the cleaned RCS + LO2 count (su_subsets.cleaned) is set against weather summed
over the preceding months and years (Paradise SNOTEL, climate.snotel):
  pdd_90 / pdd_365 / pdd_730   positive degree days (daily mean T > 0 C, summed) over the previous 90 / 365 / 730 days
  prev_summer                  PDD of the most recent completed Jun-Sep (this year's from October on, else last year's)
  swe_peak                     peak snow water equivalent of the current water year (snow loading)
Monthly su rate (months with >= 10 usable days), as a log anomaly from its calendar-month mean; each predictor as an
anomaly from its calendar-month mean. Spearman r; p from swapping whole years of weather between years (keeps the
seasonal cycle and the within-year run of weather), 2000 draws. For all su and the LO2 size thirds (small, large), all
months and summer months (Jun-Sep) only. Plus the yearly version: su per day per year against last summer's PDD.

  ~/miniconda3/envs/surface/bin/python src/trends/climate_lag.py
Out: data/trends/climate_lag.txt / .json
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR
from climate import snotel
from su_subsets import cleaned

RNG = np.random.default_rng(0)
NPERM = 2000
PRED = ["pdd_90", "pdd_365", "pdd_730", "prev_summer", "swe_peak"]


def monthly_weather():
    w = snotel()
    w = w.reindex(pd.date_range(w.index.min(), w.index.max()))
    pdd = w.tavg.clip(lower=0).fillna(0)
    first = w.tavg.first_valid_index()                       # windows reaching before the record starts -> NaN
    rows = []
    for m in pd.period_range("2010-01", "2025-12", freq="M"):
        t0 = m.to_timestamp()
        r = dict(ym=str(m), year=m.year, month=m.month)
        for k in (90, 365, 730):
            r[f"pdd_{k}"] = pdd[(pdd.index >= t0 - pd.Timedelta(days=k)) & (pdd.index < t0)].sum() if t0 - pd.Timedelta(days=k) >= first else np.nan
        sy = m.year if m.month >= 10 else m.year - 1
        r["prev_summer"] = pdd[(pdd.index >= f"{sy}-06-01") & (pdd.index < f"{sy}-10-01")].sum() if pd.Timestamp(f"{sy}-06-01") >= first else np.nan
        wy = m.year if m.month <= 9 else m.year + 1
        r["swe_peak"] = w.swe[(w.index >= f"{wy - 1}-10-01") & (w.index < f"{wy}-10-01")].max()
        rows.append(r)
    W = pd.DataFrame(rows)
    for c in PRED:
        W[c] = W[c] - W.groupby("month")[c].transform("mean")
    return W


def perm_r(x, y, years, months):
    """Spearman r of x and y; p from permuting whole years of x (same calendar month kept)."""
    ok = np.isfinite(x) & np.isfinite(y)
    r = stats.spearmanr(x[ok], y[ok])[0]
    uy = np.unique(years)
    key = {(a, b): v for a, b, v in zip(years, months, x)}
    null = []
    for _ in range(NPERM):
        p = dict(zip(uy, RNG.permutation(uy)))
        xp = np.array([key.get((p[a], b), np.nan) for a, b in zip(years, months)])
        k = ok & np.isfinite(xp)
        null.append(stats.spearmanr(xp[k], y[k])[0])
    return round(float(r), 2), round(float((np.abs(null) >= abs(r)).mean()), 3), int(ok.sum())


def main():
    S, D, _ = cleaned()
    q = np.quantile(S.la, [1 / 3, 2 / 3])
    S["size"] = np.select([S.la < q[0], S.la < q[1]], ["small", "medium"], "large")
    S["ym"], D["ym"] = S.d.str[:7], D.d.str[:7]
    W = monthly_weather()
    nd = D.groupby("ym").size()
    T = [f"cleaned su {len(S)}; months with >= 10 usable days: {(nd >= 10).sum()}",
         "Spearman r of the monthly log su-rate anomaly with weather anomalies, p from swapping whole years of weather (n months)"]
    out = {}
    for name, s in [("all su", S), ("small third", S[S["size"] == "small"]), ("large third", S[S["size"] == "large"])]:
        M = W.set_index("ym").join(pd.DataFrame(dict(n=s.groupby("ym").size(), days=nd))).dropna(subset=["days"])
        M = M[M.days >= 10].copy()
        M["n"] = M.n.fillna(0)
        lr = np.log((M.n + 0.5) / M.days)
        M["y"] = lr - lr.groupby(M.month).transform("mean")
        out[name] = {}
        for season, ms in [("all months", range(1, 13)), ("Jun-Sep", [6, 7, 8, 9])]:
            m = M[M.month.isin(ms)]
            res = {c: perm_r(m[c].to_numpy(), m.y.to_numpy(), m.year.to_numpy(), m.month.to_numpy()) for c in PRED}
            out[name][season] = res
            T.append(f"  {name:12s} {season:10s} " + "  ".join(f"{c} r={v[0]:+.2f} p={v[1]:.3f}" for c, v in res.items()) + f"  (n={len(m)})")
    # yearly: su per usable day against last summer's PDD and the 2-year PDD
    Y = []
    for y, g in D.groupby("year"):
        if len(g) < 60:
            continue
        Y.append(dict(year=y, rate=(S.year == y).sum() / len(g),
                      prev_summer=float(W[(W.year == y) & (W.month == 1)].prev_summer.iloc[0]),
                      pdd_730=float(W[(W.year == y) & (W.month == 1)].pdd_730.iloc[0])))
    Y = pd.DataFrame(Y).dropna()
    ry = {c: [round(float(v), 2) for v in stats.spearmanr(Y.rate, Y[c])] for c in ["prev_summer", "pdd_730"]}
    T.append(f"\nyearly (n={len(Y)} years): su per day vs last summer's PDD r={ry['prev_summer'][0]:+.2f} p={ry['prev_summer'][1]:.2f}; "
             f"vs PDD of the 2 years before r={ry['pdd_730'][0]:+.2f} p={ry['pdd_730'][1]:.2f}")
    T.append("  " + " ".join(f"{int(r.year) % 100:02d}: {r.rate:.2f}/d ({r.prev_summer:+.0f})" for r in Y.itertuples()) + "   (last summer's PDD anomaly)")
    out["yearly"] = dict(r=ry, rows=Y.round(3).to_dict("records"))
    T.append("\nPDD anomalies are degree-days at Paradise (1,563 m); one summer's spread is about +-150 degree-days.")
    open(os.path.join(TR, "climate_lag.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "climate_lag.json"), "w"), indent=1, default=float)
    print("\n".join(T))


if __name__ == "__main__":
    main()
