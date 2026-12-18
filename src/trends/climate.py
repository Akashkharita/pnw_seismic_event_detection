"""Weather and the surface-event rate: can snow and temperature explain the year-to-year swings of the old-network su
count (old_trend.py, old-site labels)?

Weather: NRCS SNOTEL 679 Paradise (1,570 m, 7.7 km S of the summit), daily snow water equivalent, snow depth, precip
increment, mean / max / min air temperature (data/trends/climate/paradise_snotel_raw.csv, downloaded from the NRCS
report generator; converted to mm, cm, deg C).
Counts: old-rule su per day with all four old sites usable; "all" sizes and "big" (S >= -6.6, M ~0.8).

  (1) daily response: su rate in bins of summer max temperature and of winter precipitation / new snow, relative to
      the season's mean rate (Poisson 90% range);
  (2) monthly anomalies: log rate minus its calendar-month mean against weather anomalies (Spearman; p from shuffling
      years within each calendar month, which keeps the seasonal cycle);
  (3) annual: su rate per year against summer temperature, melt-season degree days, peak SWE, melt-out date, precip.

  ~/miniconda3/envs/surface/bin/python src/trends/climate.py
Out: data/trends/climate.txt, climate.json
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import old_rule, TR

BIG = -6.6
RNG = np.random.default_rng(0)


def snotel():
    w = pd.read_csv(os.path.join(TR, "climate", "paradise_snotel_raw.csv"), comment="#")
    w.columns = ["day", "swe", "depth", "pacc", "prcp", "tavg", "tmax", "tmin"]
    w["day"] = pd.to_datetime(w.day)
    w[["swe", "pacc", "prcp"]] *= 25.4                     # in -> mm
    w["depth"] *= 2.54                                     # in -> cm
    for c in ["tavg", "tmax", "tmin"]:
        w[c] = (w[c] - 32) / 1.8
        w.loc[(w[c] < -40) | (w[c] > 40), c] = np.nan      # sensor spikes
    w.loc[w.prcp < 0, "prcp"] = np.nan
    w["new_snow"] = w.depth.diff().clip(lower=0)           # cm of depth gained since the day before
    return w.set_index("day")


def pois(n, d):
    """Rate n / d and its 90% Poisson range."""
    lo = stats.chi2.ppf(0.05, 2 * n) / 2 if n else 0.0
    hi = stats.chi2.ppf(0.95, 2 * n + 2) / 2
    return [round(n / d, 3), round(lo / d, 3), round(hi / d, 3)]


def response(df, col, bins, labels, months, ycol):
    """Rate of ycol per day in bins of col, over the given months, relative to the mean rate there."""
    x = df[df.index.month.isin(months)].dropna(subset=[col])
    mean = x[ycol].sum() / len(x)
    out = []
    for lab, (a, b) in zip(labels, zip(bins[:-1], bins[1:])):
        g = x[(x[col] >= a) & (x[col] < b)]
        if len(g):
            r = pois(int(g[ycol].sum()), len(g))
            out.append(dict(bin=lab, days=len(g), n=int(g[ycol].sum()), rel=[round(v / mean, 2) for v in r]))
    return dict(mean=round(mean, 3), bins=out)


def perm_spearman(a, b, groups, B=2000):
    """Spearman r and a two-sided p from shuffling b within groups."""
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, g = a[ok], b[ok], groups[ok]
    r = stats.spearmanr(a, b)[0]
    idx = [np.where(g == k)[0] for k in np.unique(g)]
    null = []
    for _ in range(B):
        bb = b.copy()
        for i in idx:
            bb[i] = b[RNG.permutation(i)]
        null.append(stats.spearmanr(a, bb)[0])
    return round(float(r), 2), round(float((np.abs(null) >= abs(r)).mean()), 3), int(ok.sum())


def main():
    E, O, full = old_rule()
    w = snotel()
    su = O[O.old_label == "su"]
    D = pd.DataFrame(index=full)
    D["all"] = su.groupby("dayt").size().reindex(full, fill_value=0)
    D["big"] = su[su.S >= BIG].groupby("dayt").size().reindex(full, fill_value=0)
    D = D.join(w, how="left")
    T = [f"old-rule su on {len(D)} days with all 4 old sites usable; Paradise SNOTEL weather"]
    res = {}

    # (1) daily response
    res["summer_tmax"] = {y: response(D, "tmax", [-20, 10, 15, 20, 25, 40], ["<10", "10-15", "15-20", "20-25", ">25"], [6, 7, 8, 9], y) for y in ["all", "big"]}
    res["winter_prcp"] = {y: response(D, "prcp", [0, 0.1, 10, 30, 60, 500], ["0", "0-10", "10-30", "30-60", ">60"], [11, 12, 1, 2, 3], y) for y in ["all", "big"]}
    res["winter_snow"] = {y: response(D, "new_snow", [0, 0.5, 10, 20, 40, 300], ["0", "0-10", "10-20", "20-40", ">40"], [11, 12, 1, 2, 3], y) for y in ["all", "big"]}
    res["winter_tmax"] = {y: response(D, "tmax", [-30, -5, 0, 3, 6, 30], ["<-5", "-5-0", "0-3", "3-6", ">6"], [11, 12, 1, 2, 3], y) for y in ["all", "big"]}
    for k, lab in [("summer_tmax", "Jun-Sep, daily max temperature (C)"), ("winter_prcp", "Nov-Mar, daily precipitation (mm)"),
                   ("winter_snow", "Nov-Mar, new snow (cm)"), ("winter_tmax", "Nov-Mar, daily max temperature (C)")]:
        T.append(f"\n(1) {lab}: su rate relative to the season mean [90% range]")
        for y in ["all", "big"]:
            T.append(f"  {y:3s} (mean {res[k][y]['mean']}/day): " + "  ".join(f"{b['bin']}: {b['rel'][0]} [{b['rel'][1]}-{b['rel'][2]}] ({b['days']} d)" for b in res[k][y]["bins"]))

    # (2) monthly anomalies
    M = D.groupby(D.index.to_period("M")).agg(days=("all", "size"), all=("all", "sum"), big=("big", "sum"), tavg=("tavg", "mean"),
                                              tmax=("tmax", "mean"), prcp=("prcp", "mean"), snow=("new_snow", "mean"), depth=("depth", "mean"))
    sw = w.swe.resample("M").last().diff(); sw.index = sw.index.to_period("M")
    M["dswe"] = sw.reindex(M.index)
    M = M[M.days >= 10]
    M["mon"] = M.index.month
    an = {}
    T.append("\n(2) monthly anomalies (months with >= 10 full days): Spearman r of log su rate vs weather, both minus calendar-month means; p by shuffling years within month")
    for y in ["all", "big"]:
        lr = np.log((M[y] + 0.5) / M.days)
        ya = (lr - lr.groupby(M.mon).transform("mean")).to_numpy()
        an[y] = {}
        for c in ["tavg", "tmax", "prcp", "snow", "depth", "dswe"]:
            xa = (M[c] - M[c].groupby(M.mon).transform("mean")).to_numpy()
            for season, ms in [("all months", range(1, 13)), ("Jun-Sep", [6, 7, 8, 9]), ("Nov-Mar", [11, 12, 1, 2, 3])]:
                k = M.mon.isin(ms).to_numpy()
                an[y][f"{c}|{season}"] = perm_spearman(xa[k], ya[k], M.mon.to_numpy()[k], B=1000)
        T.append(f"  {y}: " + "  ".join(f"{k} r={v[0]} p={v[1]}" for k, v in an[y].items() if v[1] < 0.1 or k.endswith("all months")))
    res["monthly"] = an

    # (3) annual
    yrs = [y for y in range(2010, 2026) if (D.index.year == y).sum() >= 60]
    A = []
    for y in yrs:
        d = D[D.index.year == y]
        ws = w[(w.index >= f"{y - 1}-10-01") & (w.index < f"{y}-10-01")]           # water year ending in y
        pk = ws.swe.idxmax() if ws.swe.notna().any() else None
        after = ws[ws.index > pk] if pk is not None else ws.iloc[:0]
        mo = after[after.swe <= 0].index.min() if len(after) else None
        sm = w[(w.index >= f"{y}-06-01") & (w.index < f"{y}-10-01")]
        A.append(dict(year=y, all=round(d["all"].mean(), 3), big=round(d["big"].mean(), 3),
                      big_summer=round(d["big"][d.index.month.isin([6, 7, 8, 9])].mean(), 3),
                      big_winter=round(d["big"][d.index.month.isin([11, 12, 1, 2, 3])].mean(), 3),
                      tmax_jjas=round(sm.tmax.mean(), 2), pdd=round(w[(w.index >= f"{y}-05-01") & (w.index < f"{y}-11-01")].tavg.clip(lower=0).sum(), 0),
                      swe_peak=round(ws.swe.max(), 0), meltout_doy=(int(mo.dayofyear) if mo is not None and mo == mo else None),
                      prcp_wy=round(ws.prcp.sum(), 0)))
    A = pd.DataFrame(A)
    T.append("\n(3) annual (water year for snow / precip): Spearman r with su per day\n" + A.to_string(index=False))
    corr = {}
    for y in ["all", "big", "big_summer", "big_winter"]:
        corr[y] = {c: [round(float(v), 2) for v in stats.spearmanr(A[y], A[c], nan_policy="omit")] for c in ["tmax_jjas", "pdd", "swe_peak", "meltout_doy", "prcp_wy"]}
        T.append(f"  {y}: " + "  ".join(f"{c} r={v[0]} p={v[1]}" for c, v in corr[y].items()))
    res["annual"] = A.to_dict("records"); res["annual_corr"] = corr
    open(os.path.join(TR, "climate.txt"), "w").write("\n".join(T))
    json.dump(res, open(os.path.join(TR, "climate.json"), "w"), default=lambda o: None if o != o else (int(o) if isinstance(o, np.integer) else float(o)))
    print("\n".join(T))


if __name__ == "__main__":
    main()
