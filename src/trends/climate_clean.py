"""What drives the surface-event rate, and how much should 15 years of warming have changed it? On the cleaned RCS + LO2
count (su_subsets.cleaned: no v13 training events, no noisy LO2 days, no bad RCS months), with Paradise SNOTEL weather
(climate.snotel; 1,570 m, 7.7 km S of the summit; the summit is ~18 C colder at a 6.5 C/km lapse rate).

Daily su counts are fitted with a negative-binomial GLM:
    log rate = calendar month + b_T,season * Tmax anomaly (3-day mean, vs the day-of-year normal)
             + b_P,season * log(1 + precip mm) + b_S * log(1 + new snow cm) (Nov-Mar) [+ trend * year]
seasons: summer Jun-Sep, winter Nov-Mar, shoulder Apr-May / Oct. 90% ranges from a bootstrap over years.
  A. sensitivities: rate factor per +1 C, per doubling of (1 + precip), per doubling of (1 + new snow)
  B. trend: 15-year factor without and with the weather terms (does weather explain or hide a trend?)
  C. weather-only expectation: the fitted weather terms on the actual weather, no trend; 15-year factor of its yearly
     mean = how much 2010-25 weather alone should have moved su. Plus the weather trends themselves.
  D. has the temperature response changed? b_T,summer fitted for 2010-17 and 2018-25 separately.
For all su and the LO2 size thirds (small, large).

  ~/miniconda3/envs/surface/bin/python src/trends/climate_clean.py
Out: data/trends/climate_clean.txt / .json
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
import statsmodels.api as sm

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from climate import snotel
from su_subsets import cleaned

warnings.filterwarnings("ignore")
B = 300
RNG = np.random.default_rng(0)
SEASON = {6: "summer", 7: "summer", 8: "summer", 9: "summer", 11: "winter", 12: "winter", 1: "winter", 2: "winter", 3: "winter",
          4: "shoulder", 5: "shoulder", 10: "shoulder"}


def weather():
    w = snotel()
    w = w.reindex(pd.date_range(w.index.min(), w.index.max()))
    doy = w.index.dayofyear
    norm = w.tmax.groupby(doy).mean().rolling(31, center=True, min_periods=1).mean()
    w["t_anom"] = (w.tmax - norm.reindex(doy).to_numpy()).rolling(3, min_periods=2).mean()
    w["lp"] = np.log2(1 + w.prcp.fillna(0))
    w["ls"] = np.log2(1 + w.new_snow.fillna(0))
    return w


def design(X, trend=True, split=None):
    c = pd.DataFrame(index=X.index)
    for m in range(2, 13):
        c[f"m{m}"] = (X.month == m).astype(float)
    for s in ["summer", "winter", "shoulder"]:
        k = (X.season == s).astype(float)
        if s == "summer" and split is not None:
            c["T_summer_early"] = X.t_anom * k * (X.year <= split)
            c["T_summer_late"] = X.t_anom * k * (X.year > split)
        else:
            c[f"T_{s}"] = X.t_anom * k
        c[f"P_{s}"] = X.lp * k
    c["S_winter"] = X.ls * (X.season == "winter")
    if trend:
        c["trend"] = (X.year - 2017.5) / 15
    return sm.add_constant(c)


def fit(X, y, **kw):
    d = design(X, **kw)
    return sm.GLM(y, d, family=sm.families.NegativeBinomial(alpha=0.3)).fit(), d


def boot(X, y, fn):
    """fn(result, X, design) -> dict of numbers; percentiles over a bootstrap of whole years."""
    yrs = X.year.unique()
    out = []
    for _ in range(B):
        pick = RNG.choice(yrs, len(yrs))
        idx = np.concatenate([np.where(X.year.to_numpy() == v)[0] for v in pick])
        Xb, yb = X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)
        try:
            out.append(fn(Xb, yb))
        except Exception:
            pass
    o = pd.DataFrame(out)
    return {k: [round(float(o[k].quantile(.05)), 3), round(float(o[k].quantile(.95)), 3)] for k in o}


def main():
    S, D, _ = cleaned()
    w = weather()
    q = np.quantile(S.la, [1 / 3, 2 / 3])
    S["size"] = np.select([S.la < q[0], S.la < q[1]], ["small", "medium"], "large")
    X = D[["d", "year", "month"]].copy()
    X["season"] = X.month.map(SEASON)
    X["dt"] = pd.to_datetime(X.d)
    X = X.merge(w[["t_anom", "lp", "ls"]], left_on="dt", right_index=True, how="left").dropna(subset=["t_anom"]).reset_index(drop=True)
    T = [f"cleaned su {len(S)} on {len(X)} usable days with Paradise weather; size thirds at LO2 log amplitude {q[0]:.2f}, {q[1]:.2f}"]
    out = {}

    # weather trends at Paradise, 2010-2025
    yrs = range(2010, 2026)
    wy = pd.DataFrame(dict(
        tmax_jjas={y: w.tmax[(w.index.year == y) & w.index.month.isin([6, 7, 8, 9])].mean() for y in yrs},
        tmax_ndjfm={y: w.tmax[((w.index.year == y) & w.index.month.isin([1, 2, 3])) | ((w.index.year == y - 1) & w.index.month.isin([11, 12]))].mean() for y in yrs},
        prcp_ndjfm={y: w.prcp[((w.index.year == y) & w.index.month.isin([1, 2, 3])) | ((w.index.year == y - 1) & w.index.month.isin([11, 12]))].sum() for y in yrs},
        swe_peak={y: w.swe[((w.index.year == y) & (w.index.month <= 9)) | ((w.index.year == y - 1) & (w.index.month >= 10))].max() for y in yrs}))
    sl = {c: np.polyfit(wy.index, wy[c], 1)[0] * 15 for c in wy}
    T.append("\nweather at Paradise 2010-25, change over 15 years (linear fit): " + ", ".join(
        f"{c} {sl[c]:+.1f}" + (" C" if c.startswith("tmax") else " mm") for c in wy) + "  (Jun-Sep / Nov-Mar)")
    out["weather_trend"] = {c: round(float(v), 2) for c, v in sl.items()}

    groups = [("all su", S), ("small third", S[S["size"] == "small"]), ("large third", S[S["size"] == "large"])]
    for name, s in groups:
        y = s.groupby("d").size().reindex(X.d, fill_value=0).reset_index(drop=True)
        r, d = fit(X, y)
        # A. sensitivities
        sens = {k: float(np.exp(r.params[k])) for k in r.params.index if k[0] in "TPS" and "_" in k}
        def f_sens(Xb, yb):
            rb, _ = fit(Xb, yb)
            return {k: float(np.exp(rb.params[k])) for k in sens}
        ci = boot(X, y, f_sens)
        T.append(f"\n{name}: {int(y.sum())} events, {y.mean():.2f}/day")
        T.append("  A. rate factor per +1 C (3-day Tmax anomaly) | per doubling of 1+precip | per doubling of 1+new snow, [90%]")
        for k, v in sens.items():
            star = " *" if ci[k][0] > 1 or ci[k][1] < 1 else ""
            T.append(f"     {k:14s} x{v:.3f} [{ci[k][0]:.3f}-{ci[k][1]:.3f}]{star}")
        # B. trend without / with weather
        def trend_only(Xb, yb):
            d0 = sm.add_constant(pd.DataFrame({**{f"m{m}": (Xb.month == m).astype(float) for m in range(2, 13)}, "trend": (Xb.year - 2017.5) / 15}))
            return float(np.exp(sm.GLM(yb, d0, family=sm.families.NegativeBinomial(alpha=0.3)).fit().params["trend"]))
        t0 = trend_only(X, y)
        t1 = float(np.exp(r.params["trend"]))
        ci_t = boot(X, y, lambda Xb, yb: {"t0": trend_only(Xb, yb), "t1": float(np.exp(fit(Xb, yb)[0].params["trend"]))})
        T.append(f"  B. 15-year factor: without weather x{t0:.2f} [{ci_t['t0'][0]:.2f}-{ci_t['t0'][1]:.2f}]   with weather x{t1:.2f} [{ci_t['t1'][0]:.2f}-{ci_t['t1'][1]:.2f}]")
        # C. weather-only expectation
        rw, dw = fit(X, y, trend=False)
        mcols = [c for c in dw if c.startswith("m") or c == "const"]
        pred_w = np.exp(dw.drop(columns=mcols) @ rw.params.drop(mcols))     # weather part only (seasonal cycle removed)
        yr_mean = pred_w.groupby(X.year).mean()
        fw = factor({int(k): float(v) for k, v in yr_mean.items()})
        T.append(f"  C. weather alone, 2010-25 weather through the fitted response: 15-year factor x{fw['f']} [{fw['lo']}-{fw['hi']}]; "
                 f"yearly weather effect " + " ".join(f"{int(k) % 100:02d}:{v:.2f}" for k, v in yr_mean.items()))
        # D. summer temperature response early vs late
        rs, _ = fit(X, y, split=2017)
        e, l = float(np.exp(rs.params["T_summer_early"])), float(np.exp(rs.params["T_summer_late"]))
        ci_s = boot(X, y, lambda Xb, yb: (lambda rr: {"e": float(np.exp(rr.params["T_summer_early"])), "l": float(np.exp(rr.params["T_summer_late"]))})(fit(Xb, yb, split=2017)[0]))
        T.append(f"  D. summer response per +1 C: 2010-17 x{e:.3f} [{ci_s['e'][0]:.3f}-{ci_s['e'][1]:.3f}]   2018-25 x{l:.3f} [{ci_s['l'][0]:.3f}-{ci_s['l'][1]:.3f}]")
        out[name] = dict(sens={k: [round(v, 3)] + ci[k] for k, v in sens.items()}, trend_raw=[round(t0, 3)] + ci_t["t0"],
                         trend_weather=[round(t1, 3)] + ci_t["t1"], weather_only=fw, weather_yearly={int(k): round(float(v), 3) for k, v in yr_mean.items()},
                         summer_T_early=[round(e, 3)] + ci_s["e"], summer_T_late=[round(l, 3)] + ci_s["l"])
    T.append("\n* = 90% range excludes no effect. Summit air is ~18 C colder than Paradise; anomalies, not absolute values, are used.")
    open(os.path.join(TR, "climate_clean.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "climate_clean.json"), "w"), indent=1, default=float)
    print("\n".join(T))


if __name__ == "__main__":
    main()
