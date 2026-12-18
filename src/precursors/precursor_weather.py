"""Does hourly weather explain the precursor rise before big Rainier rock & ice failures? (follow-up to C67, C68)

Weather: ERA5 hourly at the summit grid point (Open-Meteo archive, models=era5, 0.25 deg; temperature lapse-adjusted
to 4,399 m, so used only as an anomaly; 10-m gusts track storms), WX below.
For each isolated rock & ice failure and each random time (precursor_where.prepare: same targets and rules), the weather
in the 24 h before: mean gust, maximum gust, temperature anomaly (against the same day of year and hour, 31-day
smoothed), precipitation and snowfall.
  1. Were the big failures preceded by unusual weather? Target mean against the random-time mean, with the 5-95%
     range of random sets of the same size.
  2. Weather-matched control: each target is paired with the WX_K random times whose weather is closest (standardised
     distance over the five features); the rise in each event set is then judged against these matched times.
     If weather makes a rise, the matched control rises too and the adjusted ratio (target / matched) falls to ~1.
  3. Within the random times: does windy or warm weather raise the counts in each set (top vs bottom third)?

  ~/miniconda3/envs/surface/bin/python src/precursors/precursor_weather.py
Out: data/precursors/weather.json, weather.txt
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from precursors import OUT
from precursor_where import prepare

WX = "/data/wsd01/ak287/trends/climate/era5_rainier_hourly.json"
WX_K = 50
SETS = ["su 0-3 km", "su 3-6 km", "su 6-15 km", "other 8-99 km", "other: noise", "other: eq"]
WINDOWS = ["1 h", "6 h", "24 h"]
FEATS = ["gust_mean", "gust_max", "t_anom", "precip", "snow"]
RNG = np.random.default_rng(5)


def hourly():
    j = json.load(open(WX))["hourly"]
    w = pd.DataFrame(j).rename(columns={"temperature_2m": "t", "wind_gusts_10m": "gust", "precipitation": "precip", "snowfall": "snow"})
    w.index = pd.to_datetime(w.pop("time"), utc=True)
    key = w.index.dayofyear * 24 + w.index.hour
    clim = w.t.groupby(key).mean()
    clim = pd.Series(np.convolve(np.r_[clim.values[-372:], clim.values, clim.values[:372]], np.ones(31 * 24 + 1) / (31 * 24 + 1), "same")[372:-372], clim.index)
    w["t_anom"] = w.t - clim.reindex(key).to_numpy()
    return w


def features(w, t0):
    end = pd.Timestamp(t0, unit="s", tz="UTC").floor("h")
    x = w.loc[end - pd.Timedelta(hours=24):end - pd.Timedelta(hours=1)]
    return dict(gust_mean=x.gust.mean(), gust_max=x.gust.max(), t_anom=x.t_anom.mean(), precip=x.precip.sum(), snow=x.snow.sum())


def main():
    obs, nl = prepare()
    w = hourly()
    Fo = pd.DataFrame([features(w, o["t0"]) for o in obs])
    Fn = pd.DataFrame([features(w, o["t0"]) for o in nl])
    R, L = {}, [f"isolated rock & ice failures (n={len(obs)}), random times {len(nl)}; ERA5 hourly at the summit grid point, 24 h before"]

    # 1. weather before the failures
    L.append("\n1. weather in the 24 h before: failures vs random times [random 5-95% of the mean]")
    R["weather"] = {}
    for f in FEATS:
        ix = RNG.integers(0, len(Fn), (2000, len(Fo)))
        m = Fn[f].to_numpy()[ix].mean(1)
        R["weather"][f] = dict(failures=round(float(Fo[f].mean()), 2), random=round(float(Fn[f].mean()), 2),
                               random_05=round(float(np.quantile(m, .05)), 2), random_95=round(float(np.quantile(m, .95)), 2))
        r = R["weather"][f]
        L.append(f"  {f:10s} {r['failures']:7.2f} vs {r['random']:7.2f} [{r['random_05']:.2f}, {r['random_95']:.2f}]")

    # 2. weather-matched control
    mu, sd = Fn[FEATS].mean(), Fn[FEATS].std()
    Zo, Zn = ((Fo[FEATS] - mu) / sd).to_numpy(), ((Fn[FEATS] - mu) / sd).to_numpy()
    nbr = [np.argsort(((Zn - z) ** 2).sum(1))[:WX_K] for z in Zo]
    L.append(f"\n2. rise (window before / month before): failures, against all random times [95%] and against the {WX_K} "
             f"weather-closest random times per failure (matched median [95%]); adjusted = failures / matched median")
    R["matched"] = {}
    for s_ in SETS:
        txt, R["matched"][s_] = [], {}
        for wn in WINDOWS:
            k = f"{s_} {wn}"
            n, e = np.sum([o[k] for o in obs], axis=0)
            v = np.array([o[k] for o in nl])
            pick = np.array([nb[RNG.integers(0, WX_K, 2000)] for nb in nbr]).T          # 2000 draws x targets
            d = v[pick].sum(1)
            mr = d[:, 0] / np.maximum(d[:, 1], 1e-9)
            ua = v[RNG.integers(0, len(v), (2000, len(obs)))].sum(1)
            ur = ua[:, 0] / np.maximum(ua[:, 1], 1e-9)
            r = R["matched"][s_][wn] = dict(ratio=round(float(n / e), 2), random_95=round(float(np.quantile(ur, .95)), 2),
                                            matched_median=round(float(np.median(mr)), 2), matched_95=round(float(np.quantile(mr, .95)), 2),
                                            adjusted=round(float(n / e / np.median(mr)), 2))
            txt.append(f"{wn} x{r['ratio']} [{r['random_95']}] matched x{r['matched_median']} [{r['matched_95']}] adj x{r['adjusted']}")
        L.append(f"  {s_:14s} " + " | ".join(txt))

    # 3. within random times: weather effect on the 24-h counts
    L.append("\n3. random times only: 24-h rise when the 24 h before was in the top vs bottom third of gust and of temperature anomaly")
    R["effect"] = {}
    for f in ["gust_mean", "t_anom", "precip"]:
        lo, hi = Fn[f].quantile([1 / 3, 2 / 3])
        R["effect"][f] = {}
        txt = []
        for s_ in SETS:
            v = np.array([o[f"{s_} 24 h"] for o in nl])
            rt = lambda m: v[m].sum(0)[0] / max(v[m].sum(0)[1], 1e-9)
            a, b = rt((Fn[f] >= hi).to_numpy()), rt((Fn[f] <= lo).to_numpy())
            R["effect"][f][s_] = dict(top=round(float(a), 2), bottom=round(float(b), 2))
            txt.append(f"{s_} x{a:.2f}/x{b:.2f}")
        L.append(f"  {f:10s} top/bottom third: " + "  ".join(txt))
    json.dump(R, open(os.path.join(OUT, "weather.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "weather.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
