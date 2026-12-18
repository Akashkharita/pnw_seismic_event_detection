"""Snow-condition and location tests: the seismic shape finds the fall family but cannot tell an avalanche from a rockfall
or ice fall. Do weather and location? An avalanche needs loaded snow (new snowfall, wind, then warming); a rockfall or
ice fall does not.

Weather: ERA5 hourly at the summit grid cell (snowfall cm, rain mm, 2-m temperature, wind). Per time t:
  snow72  snowfall over t-72..t h          rain72  rain over t-72..t h
  tmax24  max temperature over t-24..t h   wind24  mean wind over t-24..t h
Each value becomes a SEASONAL ANOMALY PERCENTILE: its mid-rank among all hours within +-15 days of the same calendar day
in all years. 0.5 = an ordinary day for that time of year; season alone cannot make it high.

  refs     reference events (NPS / ESEC / flow log): mean anomaly percentile per class, one value per 14-day episode;
           p from drawing the same number of random hours from each episode's own calendar window (N_MC)
  catalog  clustering sample su (34k): share of fall-like events (template score above the class median of the
           references; the slow k=4 cluster) in the top vs bottom third of snow72 anomaly, Nov-May; also rain72 and tmax24.
           Null: whole calendar years of weather given to other years (N_PERM), so event episodes stay together.
  rate     full catalogue, Nov-Apr days with calm weather now (no snowfall that day, wind below the season median):
           daily su (M>=1) after a snowy 3 days vs after a dry 3 days; eq as the detection control
  loc      well-located sample su (catalog_columns loc_ok): DEM surface elevation and distance from the summit, fall-like vs other su,
           winter (Dec-Apr) vs summer (Jun-Sep), and winter after new snow vs not; day-block bootstrap CI
  ~/miniconda3/envs/surface/bin/python src/source/snow_location.py
Out: W/snow_location/ (weather.parquet, events.parquet, result.json)
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
from source_tests import chain                                 # noqa: E402

O = os.path.join(P.W, "snow_location")
ERA5 = "/data/wsd01/ak287/trends/climate/era5_rainier_hourly.json"
DEM = "/data/wsd01/ak287/locate/tune/dem.npz"
CAT = "/data/wsd01/ak287/final/catalog.parquet"
SUMMIT = (46.8528, -121.7604)
WIN_D, EPISODE_D, N_MC, N_PERM, SEED = 15, 14, 2000, 500, 0
VARS = ["snow72", "rain72", "tmax24", "wind24"]
CLASSES = ["snow avalanche", "rockfall", "ice fall", "icequake", "summit LF"]
TZ = "America/Los_Angeles"


def weather():
    h = json.load(open(ERA5))["hourly"]
    w = pd.DataFrame({"t": pd.to_datetime(h["time"], utc=True), "snow": h["snowfall"], "rain": h["rain"],
                      "temp": h["temperature_2m"], "wind": h["wind_speed_10m"]}).set_index("t").astype(float)
    w = w.asfreq("h")
    out = pd.DataFrame({"snow72": w.snow.rolling(72, min_periods=60).sum(), "rain72": w.rain.rolling(72, min_periods=60).sum(),
                        "tmax24": w.temp.rolling(24, min_periods=20).max(), "wind24": w.wind.rolling(24, min_periods=20).mean(),
                        "snow24": w.snow.rolling(24, min_periods=20).sum()}, index=w.index)
    out = out[out.index >= "2010-01-01"]
    out["doy"] = np.minimum(out.index.dayofyear, 365); out["year"] = out.index.year
    return out


class Clim:
    """Seasonal anomaly percentile: mid-rank among all hours within +-WIN_D days of the same calendar day."""
    def __init__(self, w):
        self.w = w; self.sorted = {}
        d = w.doy.to_numpy()
        for v in VARS + ["snow24"]:
            x = w[v].to_numpy(); self.sorted[v] = {}
            for k in range(1, 366):
                dd = np.abs(d - k); dd = np.minimum(dd, 365 - dd)
                s = x[(dd <= WIN_D) & np.isfinite(x)]; self.sorted[v][k] = np.sort(s)

    def pct(self, v, x, doy):
        out = np.full(len(x), np.nan)
        for k in np.unique(doy):
            i = doy == k; s = self.sorted[v][int(k)]
            out[i] = (np.searchsorted(s, x[i], "left") + np.searchsorted(s, x[i], "right")) / 2 / len(s)
        return out


def at(w, t):
    """Weather row at (the hour before) each time."""
    idx = w.index.get_indexer(pd.DatetimeIndex(t).floor("h"))
    r = w.iloc[np.where(idx >= 0, idx, 0)].reset_index(drop=True)
    r.loc[idx < 0] = np.nan
    return r


def add_pct(D, w, C):
    W = at(w, D.t)
    doy = np.minimum(pd.DatetimeIndex(D.t).dayofyear, 365).to_numpy()
    for v in VARS + ["snow24"]:
        D[v] = W[v].to_numpy(); D[v + "_p"] = C.pct(v, D[v].to_numpy(), doy)
    return D


def refs(w, C, rng):
    R = pd.read_csv(os.path.join(P.W, "refs_used.csv"))
    R["t"] = pd.to_datetime(R.t0, utc=True, format="ISO8601")
    R = add_pct(R, w, C); R["ep"] = chain(R.t, EPISODE_D)
    out = {}
    for c in CLASSES:
        X = R[R.cls == c].groupby("ep").agg(t=("t", "first"), **{v: (v + "_p", "mean") for v in VARS}).reset_index()
        doy = np.minimum(pd.DatetimeIndex(X.t).dayofyear, 365).to_numpy()
        r = dict(n=int((R.cls == c).sum()), episodes=len(X))
        for v in VARS:
            obs = float(X[v].mean())
            # null: random hours from each episode's own calendar window, scored the same way
            sims = []
            for _ in range(N_MC):
                vals = np.array([C.sorted[v][int(k)][rng.integers(len(C.sorted[v][int(k)]))] for k in doy])
                sims.append(np.nanmean(C.pct(v, vals, doy)))
            sims = np.array(sims)
            r[v] = dict(mean_pct=round(obs, 3), null_mean=round(float(sims.mean()), 3),
                        p_high=float((sims >= obs - 1e-12).mean()), p_low=float((sims <= obs + 1e-12).mean()),
                        top_third=round(float((X[v] > 2 / 3).mean()), 3))
        out[c] = r
        print("[refs]", c, r["episodes"], "episodes |", {v: (r[v]["mean_pct"], r[v]["null_mean"], round(min(r[v]["p_high"], r[v]["p_low"]), 3)) for v in VARS}, flush=True)
    R[["id", "cls", "t"] + [v + "_p" for v in VARS] + VARS].to_parquet(os.path.join(O, "refs_weather.parquet"), index=False)
    return out


def events():
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"), columns=["id", "t0", "snr3", "n_sta"])
    S["t"] = pd.to_datetime(S.t0, utc=True, format="ISO8601")
    K = pd.read_csv(os.path.join(P.W, "cluster", "labels_all_ok_noimp_k4.csv"))
    T = pd.read_parquet(os.path.join(P.W, "templates", "scan.parquet")).drop(columns="t0")
    thr = json.load(open(os.path.join(P.W, "templates", "scan.json")))
    S = S.merge(K, on="id", how="left").merge(T, on="id", how="left")
    S["slow"] = S.cluster == 2
    for q in ["snow avalanche", "rockfall", "ice fall"]:
        S["tmpl_" + q.split()[-1]] = S[f"shape_{q}"] > thr[f"shape_{q}"]["threshold"]
    # sample ids are catalog_v3 ids (v2_<v3 event_id>), not final-catalogue ids: locations from catalog_columns (v3)
    C = pd.read_parquet(os.path.join(P.W, "catalog_columns.parquet"), columns=["id", "lat", "lon", "loc_ok", "M", "d_summit_km"])
    S = S.merge(C, on="id", how="left")
    S["month"] = S.t.dt.tz_convert(TZ).dt.month; S["year"] = S.t.dt.tz_convert(TZ).dt.year
    return S


GROUPS = ["tmpl_avalanche", "tmpl_rockfall", "slow"]


def year_perm_null(S, w, C, v, months, groups, rng):
    """Share difference top-bottom third of v's anomaly, with each calendar year's weather given to another year."""
    X = S[S.month.isin(months)].copy()
    def stat(p):
        hi, lo = p > 2 / 3, p < 1 / 3
        return {g: float(X[g][hi].mean() - X[g][lo].mean()) for g in groups}
    obs = stat(X[v + "_p"].to_numpy())
    yrs = np.arange(2010, 2026); null = {g: [] for g in groups}
    t = pd.DatetimeIndex(X.t)
    for _ in range(N_PERM):
        perm = rng.permutation(yrs)
        while (perm == yrs).any():
            perm = rng.permutation(yrs)
        m = dict(zip(yrs, perm))
        dy = np.array([m[y] - y for y in t.year])
        t2 = t + pd.to_timedelta(np.round(dy * 365.2425 * 24), unit="h")
        W = at(w, t2); doy = np.minimum(t2.dayofyear, 365).to_numpy()
        s = stat(C.pct(v, W[v].to_numpy(), doy))
        for g in groups:
            null[g].append(s[g])
    hi, lo = X[v + "_p"] > 2 / 3, X[v + "_p"] < 1 / 3
    res = {}
    for g in groups:
        nl = np.array(null[g])
        res[g] = dict(share_low=round(float(X[g][lo].mean()), 4), share_mid=round(float(X[g][~hi & ~lo].mean()), 4),
                      share_high=round(float(X[g][hi].mean()), 4), diff=round(obs[g], 4),
                      null_sd=round(float(np.nanstd(nl)), 4), p_two=float((np.abs(nl) >= abs(obs[g]) - 1e-12).mean()))
    res["n"] = int(len(X))
    return res


def catalog(S, w, C, rng):
    out = {}
    for v, months in [("snow72", [11, 12, 1, 2, 3, 4, 5]), ("rain72", list(range(1, 13))),
                      ("tmax24", [3, 4, 5, 6]), ("tmax24_summer", [6, 7, 8, 9]), ("wind24", [11, 12, 1, 2, 3, 4, 5])]:
        r = year_perm_null(S, w, C, v.split("_summer")[0], months, GROUPS, rng); out[v] = r
        print("[catalog]", v, months, {g: (r[g]["share_low"], r[g]["share_high"], r[g]["p_two"]) for g in GROUPS}, flush=True)
    # size control: within M thirds, snow72 effect on the avalanche-template share
    X = S[S.month.isin([11, 12, 1, 2, 3, 4, 5]) & S.M.notna()].copy(); X["mq"] = pd.qcut(X.M, 3, labels=False)
    out["snow72_by_M"] = {int(q): dict(low=round(float(g.tmpl_avalanche[g.snow72_p < 1 / 3].mean()), 4),
                                       high=round(float(g.tmpl_avalanche[g.snow72_p > 2 / 3].mean()), 4),
                                       M=[round(float(g.M.min()), 2), round(float(g.M.max()), 2)]) for q, g in X.groupby("mq")}
    print("[catalog] snow72 by M third", out["snow72_by_M"], flush=True)
    return out


def rate(w, C, rng):
    """Daily su and eq counts on calm Nov-Apr days, after snowy vs dry 3 days."""
    K = pd.read_parquet(CAT, columns=["label", "t_onset", "M"])
    K = K[(K.M >= 1) & K.label.isin(["su", "eq"])]
    K["day"] = K.t_onset.dt.tz_convert(TZ).dt.floor("D").dt.tz_localize(None)
    n = K.groupby(["day", "label"]).size().unstack(fill_value=0)
    wl = w.copy(); wl.index = wl.index.tz_convert(TZ)
    dd = pd.DataFrame({"snow_today": wl.snow24.resample("D").last(), "wind_today": wl.wind24.resample("D").last(),
                       "snow_prior": wl.snow72.shift(24).resample("D").last()})
    dd.index = dd.index.tz_localize(None)
    dd = dd.join(n, how="left").fillna({"su": 0, "eq": 0})
    dd = dd[dd.index.month.isin([11, 12, 1, 2, 3, 4]) & (dd.index >= "2010-01-02") & (dd.index < "2025-12-31")]
    doy = np.minimum(dd.index.dayofyear, 365).to_numpy()
    dd["prior_p"] = C.pct("snow72", dd.snow_prior.to_numpy(), doy)
    calm = (dd.snow_today < 0.5) & (dd.wind_today < dd.wind_today.median())
    X = dd[calm].copy(); X["year"] = X.index.year
    def stat(p):
        hi, lo = p > 2 / 3, p < 1 / 3
        return {c: float(X[c][hi].mean() / max(X[c][lo].mean(), 1e-9)) for c in ["su", "eq"]}
    obs = stat(X.prior_p.to_numpy()); null = {c: [] for c in ["su", "eq"]}
    yrs = np.unique(X.year)
    for _ in range(N_PERM):                                            # prior-snow percentile of another year, same day
        perm = dict(zip(yrs, rng.permutation(yrs)))
        idx = [X.index[i].replace(year=perm[y]) if not (X.index[i].month == 2 and X.index[i].day == 29) else X.index[i].replace(year=perm[y], day=28)
               for i, y in enumerate(X.year)]
        p2 = dd.prior_p.reindex(idx).to_numpy()
        s = stat(p2)
        for c in s:
            null[c].append(s[c])
    out = dict(n_days=int(len(X)), calm_rule="snowfall < 0.5 cm today, wind below the Nov-Apr median")
    for c in ["su", "eq"]:
        nl = np.log(np.array(null[c]))
        out[c] = dict(per_day_after_dry=round(float(X[c][X.prior_p < 1 / 3].mean()), 3), per_day_after_snow=round(float(X[c][X.prior_p > 2 / 3].mean()), 3),
                      ratio=round(obs[c], 3), p_two=float((np.abs(nl) >= abs(np.log(obs[c])) - 1e-12).mean()))
    print("[rate]", out, flush=True)
    return out


def loc(S, rng):
    D = np.load(DEM); f = RegularGridInterpolator((D["lats"], D["lons"]), D["z"], bounds_error=False)
    X = S[S.loc_ok.fillna(False).astype(bool)].copy()
    X["elev"] = f(np.c_[X.lat, X.lon]) / 1000
    X["season"] = np.where(X.month.isin([12, 1, 2, 3, 4]), "winter", np.where(X.month.isin([6, 7, 8, 9]), "summer", "other"))
    X["day"] = X.t.dt.tz_convert(TZ).dt.floor("D")
    days = X.day.unique()
    def stats(Y):
        r = {}
        for g in GROUPS:
            for s in ["winter", "summer"]:
                a, b = Y[(Y.season == s) & Y[g]], Y[(Y.season == s) & ~Y[g]]
                r[f"{g}|{s}|elev_diff"] = a.elev.median() - b.elev.median()
                r[f"{g}|{s}|dsum_diff"] = a.d_summit_km.median() - b.d_summit_km.median()
            w_ = Y[(Y.season == "winter") & Y[g]]
            r[f"{g}|winter|snow_hi_minus_lo_elev"] = w_.elev[w_.snow72_p > 2 / 3].median() - w_.elev[w_.snow72_p < 1 / 3].median()
            r[f"{g}|winter|snow_hi_minus_lo_dsum"] = w_.d_summit_km[w_.snow72_p > 2 / 3].median() - w_.d_summit_km[w_.snow72_p < 1 / 3].median()
        return r
    obs = stats(X); boots = []
    g_ = {d: i for i, d in enumerate(days)}; X["di"] = X.day.map(g_)
    grp = X.groupby("di").indices
    for _ in range(300):                                               # day-block bootstrap
        pick = rng.integers(len(days), size=len(days))
        boots.append(stats(X.iloc[np.concatenate([grp[i] for i in pick if i in grp])]))
    B = pd.DataFrame(boots)
    out = dict(n=int(len(X)), n_winter=int((X.season == "winter").sum()), n_summer=int((X.season == "summer").sum()),
               fall_elev={f"{g}|{s}": round(float(X[(X.season == s) & X[g]].elev.median()), 3) for g in GROUPS for s in ["winter", "summer"]},
               all_su_elev={s: round(float(X[X.season == s].elev.median()), 3) for s in ["winter", "summer"]},
               effects={k: dict(est=round(float(v), 3), lo=round(float(B[k].quantile(.025)), 3), hi=round(float(B[k].quantile(.975)), 3)) for k, v in obs.items()})
    for k, v in out["effects"].items():
        print("[loc]", k, v, flush=True)
    X[["id", "t", "lat", "lon", "elev", "d_summit_km", "season", "snow72_p"] + GROUPS].to_parquet(os.path.join(O, "loc.parquet"), index=False)
    return out


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    w = weather(); w.to_parquet(os.path.join(O, "weather.parquet")); C = Clim(w)
    print("weather", w.shape, flush=True)
    res = dict(refs=refs(w, C, rng))
    S = add_pct(events(), w, C); S.drop(columns=["t0"]).to_parquet(os.path.join(O, "events.parquet"), index=False)
    res["catalog"] = catalog(S, w, C, rng)
    res["rate"] = rate(w, C, rng)
    res["loc"] = loc(S, rng)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
