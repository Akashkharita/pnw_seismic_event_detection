"""Weather triggers of the well-recorded (infrasound-heard) su, 2020-07 to 2025 (10 Dec 2026).

Question: is a heard su more likely right after rain, warming, freeze-thaw, wind, humid air, wet ground, new snow or
deep/shallow snow than at other times of the same month and hour?

Design: time-stratified case-crossover. For each event, referents = the same UTC hour on every other day of the same
year-month, skipping |day offset| <= SKIP (autocorrelated weather). Per weather variable the event's mid-rank percentile
among its referents; with no trigger the mean percentile is 0.5. Effect = (mean percentile - 0.5) x 100 points, 95% CI by
event-day block bootstrap. Matching on month and hour removes the seasonal and daily cycles.

Weather (all hourly unless noted):
  ERA5 (Open-Meteo, 46.75 N 121.75 W, temperature downscaled to 4,399 m; /data/wsd01/ak287/trends/climate/era5_rainier_hourly.json)
     t_anom (vs day-of-year x hour climatology, 31-day smooth), dT24 (warming over the last 24 h), rain24/72, snow24/72,
     gust24 (max), and at the event's own surface elevation (lapse 6.5 K/km): tmax24_src, ft48_src (0 C crossings in 48 h)
  ERA5 extra (triggers/era5_extra.json): rh24 (mean relative humidity), sw24 (summed shortwave radiation)
  ERA5-Land (triggers/era5land_*.json, 0.1 deg): soilm (0-7 cm soil moisture, Paradise cell), dsoilm72 (its 72-h change),
     snowd (snow depth, NW-flank cell 2,151 m)
  SNOTEL 679 Paradise, daily (station truth): snotel_depth (cm), snotel_prcp72 (mm, 3 days ending the event day)

Groups:
  heard     su whose infrasound rule fired (heard_profile, 2020-07..2025; ~15% chance alarms)
  heard_M05 heard with M >= 0.5 (detection less sensitive to noise)
  loud      the 170 well-located heard su (loud8)
  silent    su not heard although the arrays could hear them (sens >= 0.5): same seismic detection, no sound
  eq        catalog earthquakes M >= 0.5 since 2020-07-14: NEGATIVE CONTROL (weather should not trigger them; any
            effect there = detection bias from storm noise)
A weather effect counts as a trigger only if heard differs from eq (and ideally from silent) and survives SKIP 2 vs 5.

  ~/miniconda3/envs/surface/bin/python src/subtype/heard_triggers.py
Out: /data/wsd01/ak287/subtype/triggers/{effects.csv, contrasts.csv, summary.txt, triggers.png}
"""
import os, json
import numpy as np, pandas as pd

O = "/data/wsd01/ak287/subtype/triggers"
HP = "/data/wsd01/ak287/subtype/infra_scan/heard_profile/events.parquet"
LOUD = "/data/wsd01/ak287/subtype/infra_scan/loud8/locs.csv"
CAT = "/data/wsd01/ak287/final/catalog.parquet"
ERA5 = "/data/wsd01/ak287/trends/climate/era5_rainier_hourly.json"
SNOTEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "trends", "climate", "paradise_snotel_raw.csv")
T0, T1 = pd.Timestamp("2020-07-14", tz="UTC"), pd.Timestamp("2026-01-01", tz="UTC")
NB, LAPSE, ZREF = 500, 6.5, 4.399
RNG = np.random.default_rng(0)
VARS = ["t_anom", "dT24", "tmax24_src", "ft48_src", "rain24", "rain72", "snow24", "snow72", "gust24", "rh24", "sw24",
        "soilm", "dsoilm72", "snowd", "snotel_depth", "snotel_prcp72"]


def _om(path):
    h = pd.DataFrame(json.load(open(path))["hourly"]); h.index = pd.to_datetime(h.pop("time"), utc=True); return h


def hourly():
    e = _om(ERA5); x = _om(os.path.join(O, "era5_extra.json"))
    lp = _om(os.path.join(O, "era5land_paradise.json")); lw = _om(os.path.join(O, "era5land_westflank.json"))
    W = pd.DataFrame(index=pd.date_range("2019-12-01", "2025-12-31 23:00", freq="h", tz="UTC"))
    W["t"] = e.temperature_2m; W["rain"] = e.rain; W["snow"] = e.snowfall; W["gust"] = e.wind_gusts_10m
    W["rh"] = x.relative_humidity_2m; W["sw"] = x.shortwave_radiation
    W["soilm"] = lp.soil_moisture_0_to_7cm; W["snowd"] = lw.snow_depth
    W = W.loc["2020-06-01":]
    key = W.index.dayofyear * 24 + W.index.hour
    clim = W.t.groupby(key).mean().sort_index(); n = 31 * 24 + 1
    cs = np.convolve(np.r_[clim.values[-n:], clim.values, clim.values[:n]], np.ones(n) / n, "same")[n:-n]
    W["t_anom"] = W.t - pd.Series(cs, clim.index).reindex(key).to_numpy()
    W["dT24"] = W.t - W.t.shift(24)
    for k in (24, 72):
        W[f"rain{k}"] = W.rain.rolling(k, min_periods=k // 2).sum(); W[f"snow{k}"] = W.snow.rolling(k, min_periods=k // 2).sum()
    W["gust24"] = W.gust.rolling(24, min_periods=12).max(); W["rh24"] = W.rh.rolling(24, min_periods=12).mean()
    W["sw24"] = W.sw.rolling(24, min_periods=12).sum(); W["dsoilm72"] = W.soilm - W.soilm.shift(72)
    s = pd.read_csv(SNOTEL, comment="#"); s.columns = ["day", "swe", "depth", "pacc", "prcp", "tavg", "tmax", "tmin"]
    s["day"] = pd.to_datetime(s.day); s = s.set_index("day")
    s["depth"] *= 2.54; s["prcp"] = (s.prcp * 25.4).where(s.prcp >= 0)
    s["prcp72"] = s.prcp.rolling(3, min_periods=2).sum()
    d = W.index.tz_convert("America/Los_Angeles").tz_localize(None).normalize()
    W["snotel_depth"] = s.depth.reindex(d).to_numpy(); W["snotel_prcp72"] = s.prcp72.reindex(d).to_numpy()
    return W


def groups():
    E = pd.read_parquet(HP, columns=["id", "t", "fire", "sens", "M", "surf_elev_km"]); E["t"] = pd.to_datetime(E.t, utc=True)
    E["z"] = E.surf_elev_km.fillna(E.surf_elev_km.median())
    loud = set(pd.read_csv(LOUD).query("ok").id)
    C = pd.read_parquet(CAT, columns=["id", "t_onset", "label", "M"]); C["t"] = pd.to_datetime(C.t_onset, utc=True)
    eq = C[(C.label == "eq") & (C.M >= 0.5) & (C.t >= T0) & (C.t < T1)].assign(z=3.0)
    G = {"heard": E[E.fire == 1], "heard_M05": E[(E.fire == 1) & (E.M >= 0.5)], "loud": E[E.id.isin(loud)],
         "silent": E[(E.fire != 1) & (E.sens >= 0.5)], "eq": eq}
    return {k: v[["id", "t", "z"]].reset_index(drop=True) for k, v in G.items()}


def percentiles(ev, W, skip):
    """Rows = events, cols = VARS: mid-rank percentile of the event value among its same-hour same-month referents."""
    idx = W.index; pos = pd.Series(np.arange(len(idx)), idx)
    T = W.t.to_numpy(); A = {v: W[v].to_numpy() for v in VARS if v in W}
    h = ev.t.dt.floor("h"); ok = h.isin(idx); ev, h = ev[ok.values], h[ok.values]
    out = np.full((len(ev), len(VARS)), np.nan)
    for i, (hh, z) in enumerate(zip(h, ev.z)):
        p0 = pos[hh]; ym = (hh.year, hh.month)
        offs = np.arange(-31, 32); offs = offs[np.abs(offs) > skip]
        cand = p0 + offs * 24; cand = cand[(cand >= 48) & (cand < len(idx))]
        cand = cand[[(idx[c].year, idx[c].month) == ym for c in cand]]
        if len(cand) < 8:
            continue
        rows = np.r_[p0, cand]
        for j, v in enumerate(VARS):
            if v == "tmax24_src" or v == "ft48_src":
                off = LAPSE * (ZREF - z); L = 24 if v == "tmax24_src" else 48
                win = np.stack([T[r - L + 1:r + 1] for r in rows]) + off
                val = np.nanmax(win, 1) if v == "tmax24_src" else np.sum(np.diff(np.sign(win), axis=1) != 0, 1).astype(float)
            else:
                val = A[v][rows]
            if not np.isfinite(val[0]) or np.isfinite(val[1:]).sum() < 8:
                continue
            r = val[1:][np.isfinite(val[1:])]
            out[i, j] = (np.sum(r < val[0]) + 0.5 * np.sum(r == val[0])) / len(r)
    return pd.DataFrame(out, columns=VARS).assign(day=h.dt.floor("D").to_numpy())


def boot(P, B=NB):
    """Mean percentile - 0.5 (x100) per variable with event-day block bootstrap 95% CI."""
    days = P.day.unique(); g = {d: np.where(P.day.to_numpy() == d)[0] for d in days}
    X = P[VARS].to_numpy(); est = (np.nanmean(X, 0) - 0.5) * 100
    bs = np.empty((B, len(VARS)))
    for b in range(B):
        ii = np.concatenate([g[d] for d in RNG.choice(days, len(days))]); bs[b] = (np.nanmean(X[ii], 0) - 0.5) * 100
    return est, bs


def main():
    W = hourly(); G = groups(); R, BS, lines = [], {}, []
    for skip in (2, 5):
        for k, ev in G.items():
            P = percentiles(ev, W, skip); est, bs = boot(P); BS[(k, skip)] = bs
            lo, hi = np.percentile(bs, [2.5, 97.5], 0)
            for j, v in enumerate(VARS):
                R.append(dict(group=k, skip=skip, var=v, n=int(np.isfinite(P[v]).sum()), eff=est[j], lo=lo[j], hi=hi[j]))
            print(f"done {k} skip {skip}: {len(P)} events", flush=True)
    R = pd.DataFrame(R); R.to_csv(os.path.join(O, "effects.csv"), index=False)
    # contrasts: heard groups minus negative control and minus silent (independent bootstraps -> CI of the difference)
    C = []
    for skip in (2, 5):
        for a in ("heard", "heard_M05", "loud"):
            for b in ("eq", "silent"):
                d = BS[(a, skip)] - BS[(b, skip)]; e = R.set_index(["group", "skip", "var"])
                for j, v in enumerate(VARS):
                    C.append(dict(a=a, b=b, skip=skip, var=v, diff=e.loc[(a, skip, v), "eff"] - e.loc[(b, skip, v), "eff"],
                                  lo=np.percentile(d[:, j], 2.5), hi=np.percentile(d[:, j], 97.5)))
    C = pd.DataFrame(C); C.to_csv(os.path.join(O, "contrasts.csv"), index=False)
    with open(os.path.join(O, "summary.txt"), "w") as f:
        f.write("Effect = (mean percentile among same-hour same-month referents - 0.5) x 100; 0 = no trigger\n")
        for skip in (2, 5):
            t = R[R.skip == skip].assign(s=lambda d: d.eff.round(1).astype(str) + " [" + d.lo.round(1).astype(str) + "," + d.hi.round(1).astype(str) + "]")
            f.write(f"\n== SKIP {skip} days; n events: " + ", ".join(f"{k} {int(t[t.group == k].n.max())}" for k in G) + "\n")
            f.write(t.pivot(index="var", columns="group", values="s").reindex(VARS)[list(G)].to_string() + "\n")
            c = C[(C.skip == skip)].assign(s=lambda d: d["diff"].round(1).astype(str) + " [" + d.lo.round(1).astype(str) + "," + d.hi.round(1).astype(str) + "]" + np.where((d.lo > 0) | (d.hi < 0), " *", ""))
            f.write(f"\n-- contrasts SKIP {skip} (* = CI excludes 0)\n")
            f.write(c.pivot(index="var", columns=["a", "b"], values="s").reindex(VARS).to_string() + "\n")
    plot(R)
    print(open(os.path.join(O, "summary.txt")).read()); print("TRIGGERS_DONE")


def plot(R):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    r = R[R.skip == 2]; cols = {"heard": "#b45309", "loud": "#7c2d12", "silent": "#1d4ed8", "eq": "#6b7280"}
    fig, ax = plt.subplots(figsize=(8, 7)); y = np.arange(len(VARS))
    for i, (g, c) in enumerate(cols.items()):
        s = r[r.group == g].set_index("var").reindex(VARS)
        ax.errorbar(s.eff, y + (i - 1.5) * 0.18, xerr=[s.eff - s.lo, s.hi - s.eff], fmt="o", c=c, ms=4, lw=1, label=g)
    ax.axvline(0, c="k", lw=.6); ax.set_yticks(y); ax.set_yticklabels(VARS); ax.invert_yaxis()
    ax.set_xlabel("event percentile vs same-hour same-month times, minus 50 (points)")
    ax.set_title("Weather before su: heard, silent, and earthquakes (negative control)"); ax.legend(frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(O, "triggers.png"), dpi=130)


if __name__ == "__main__":
    main()
