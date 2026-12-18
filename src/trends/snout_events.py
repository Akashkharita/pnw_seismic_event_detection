"""Surface events by elevation band, with a network that did not change: do events low on the glaciers (near the
snouts, where melt is fastest) respond to heat, unlike the summit-dominated RCS + LO2 count (climate_clean.py)?

Network: every station within 22 km of the summit that was usable on >= 85% of days in each year 2021-25 (SET; RCS,
STAR, PANH, OPCH drop out, RVC is gone). Days: 2021-25 with all of SET usable. Events: final-label su (final/labels.pkl)
detected by >= MIN_SET stations of SET (catalog_v2 members), relocated with SET only (fixed_loc.one_day, a4 picks +
envelope onsets, median). Rings by distance from the summit: summit < 2 km, upper 2-5 km, lower 5-10 km (most glacier
snouts lie 5-9 km out), outer > 10 km.
Per ring: su per day by year, 2024-25 / 2021-22, and the daily weather response of climate_clean.fit (negative-binomial
GLM, Paradise SNOTEL) with 90% ranges from a bootstrap over months (only five years).

  ~/miniconda3/envs/surface/bin/python src/trends/snout_events.py relocate --procs 12
  ~/miniconda3/envs/surface/bin/python src/trends/snout_events.py report
Out: /data/wsd01/ak287/trends/snout_loc/<day>.csv, all.csv, ids.csv; data/trends/snout_events.txt / .json
"""
import os, sys, glob, json, argparse, warnings
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fixed_loc as FL
from old_trend import TR
from sectors import SUMMIT
from climate_clean import weather, design, SEASON
import statsmodels.api as sm

warnings.filterwarnings("ignore")
OUT = "/data/wsd01/ak287/trends/snout_loc"
MIN_SET, MIN_USE, R_MAX = 4, 0.85, 22.0
RINGS = [("summit", 0, 2), ("upper", 2, 5), ("lower", 5, 10), ("outer", 10, 99)]
RNG = np.random.default_rng(0)
B = 300


def station_set():
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"))
    sd["s"] = sd.net + "." + sd.sta
    st = pd.read_csv(os.path.join(TR, "stations.csv"))
    near = set((st.net + "." + st.sta)[st.d_summit_km <= R_MAX])
    x = sd[sd.day.between("2021-01-01", "2025-12-31") & sd.s.isin(near)]
    u = x.assign(y=x.day.str[:4]).pivot_table(index="s", columns="y", values="usable", aggfunc="mean")
    SET = sorted(u.index[(u.reindex(columns=[str(y) for y in range(2021, 2026)]).fillna(0) >= MIN_USE).all(axis=1)])
    ok = x[x.s.isin(SET)].pivot_table(index="day", columns="s", values="usable", aggfunc="max").reindex(columns=SET).fillna(False).astype(bool).all(axis=1)
    return SET, sorted(ok.index[ok])


def relocate(procs):
    os.makedirs(OUT, exist_ok=True)
    SET, days = station_set()
    print(f"SET {len(SET)}: {SET}\nall-up days {len(days)}", flush=True)
    f = os.path.join(OUT, "ids.csv")
    if not os.path.exists(f):
        L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "day", "label"]]
        L = L[(L.label == "su") & L.day.isin(set(days))]
        n = []
        for c in pd.read_csv(os.path.join(TR, "..", "catalog_v2", "members.csv.gz"), usecols=["event_id", "sta", "tp"], chunksize=2_000_000):
            c = c[(c.tp >= pd.Timestamp("2021-01-01").timestamp()) & c.sta.isin(SET)]
            n.append(c.groupby("event_id").size())
        n = pd.concat(n).groupby(level=0).sum()
        n.index = "v2_" + n.index.astype(str)
        L["n_set"] = L.id.map(n).fillna(0).astype(int)
        L[L.n_set >= MIN_SET].to_csv(f, index=False)
    ids = pd.read_csv(f)
    print(f"su with >= {MIN_SET} SET stations: {len(ids)}", flush=True)
    dirs = [os.path.join(FL.LOC, d) for d in sorted(ids.day.unique()) if os.path.exists(os.path.join(FL.LOC, d, "DONE"))]
    with Pool(procs, FL.init, (set(ids.id),)) as p:
        for i, r in enumerate(p.imap_unordered(partial(FL.one_day, stations=set(SET), out_dir=OUT), dirs)):
            if r and i % 100 == 0:
                print(i, len(dirs), r, flush=True)
    fs = sorted(glob.glob(os.path.join(OUT, "????-??-??.csv")))
    pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 4]).to_csv(os.path.join(OUT, "all.csv"), index=False)
    print("SNOUT_DONE", flush=True)


def fit(X, y):
    d = design(X)
    return sm.GLM(y, d, family=sm.families.NegativeBinomial(alpha=0.3)).fit()


def report():
    SET, days = station_set()
    ids = pd.read_csv(os.path.join(OUT, "ids.csv"))
    loc = pd.read_csv(os.path.join(OUT, "all.csv"), usecols=["id", "lat", "lon"])
    E = ids.merge(loc, on="id", how="left")
    x = (E.lon - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0])); y = (E.lat - SUMMIT[0]) * 110.57
    E["r"] = np.hypot(x, y)
    E["ring"] = "unlocated"
    for k, a, b in RINGS:
        E.loc[(E.r >= a) & (E.r < b), "ring"] = k
    X = pd.DataFrame(dict(d=days))
    X["dt"] = pd.to_datetime(X.d); X["year"] = X.dt.dt.year; X["month"] = X.dt.dt.month; X["season"] = X.month.map(SEASON)
    X = X.merge(weather()[["t_anom", "lp", "ls"]], left_on="dt", right_index=True, how="left").dropna(subset=["t_anom"]).reset_index(drop=True)
    X["ym"] = X.d.str[:7]
    nd = X.groupby("year").size()
    T = [f"station set ({len(SET)}): {' '.join(s.split('.')[1] for s in SET)}",
         f"days 2021-25 with all of them usable: {len(X)} (per year " + " ".join(f"{y % 100:02d}:{n}" for y, n in nd.items()) + ")",
         f"final su with >= {MIN_SET} set stations: {len(E)}; located {E.lat.notna().mean():.0%}",
         "\nring: su/day by year | 2024-25 / 2021-22 | per +1 C 3-day Tmax anomaly: summer, winter | per doubling of 1+new snow (winter) [90%, bootstrap over months]"]
    out = {}
    months = X.ym.unique()
    for k in [r[0] for r in RINGS] + ["unlocated", "all"]:
        e = E if k == "all" else E[E.ring == k]
        yv = e.groupby("day").size().reindex(X.d, fill_value=0).reset_index(drop=True)
        rate = {int(yy): float(yv[X.year == yy].mean()) for yy in nd.index}
        rec = (rate[2024] + rate[2025]) / (rate[2021] + rate[2022])
        r = fit(X, yv)
        keys = ["T_summer", "T_winter", "S_winter"]
        est = {c: float(np.exp(r.params[c])) for c in keys}
        bs = []
        for _ in range(B):
            pick = RNG.choice(months, len(months))
            idx = np.concatenate([np.where(X.ym.to_numpy() == m)[0] for m in pick])
            try:
                rb = fit(X.iloc[idx].reset_index(drop=True), yv.iloc[idx].reset_index(drop=True))
                bs.append({c: float(np.exp(rb.params[c])) for c in keys})
            except Exception:
                pass
        bs = pd.DataFrame(bs)
        ci = {c: (float(bs[c].quantile(.05)), float(bs[c].quantile(.95))) for c in keys}
        star = lambda c: " *" if ci[c][0] > 1 or ci[c][1] < 1 else ""
        T.append(f"  {k:9s} n={len(e):6d}  " + " ".join(f"{yy % 100:02d}:{v:6.2f}" for yy, v in rate.items()) + f" | x{rec:.2f} | "
                 + "  ".join(f"{c} x{est[c]:.3f} [{ci[c][0]:.3f}-{ci[c][1]:.3f}]{star(c)}" for c in keys))
        out[k] = dict(n=len(e), rate=rate, recent=rec, **{c: [est[c], *ci[c]] for c in keys})
    T.append("\n* = 90% range excludes no effect. Summer = Jun-Sep, winter = Nov-Mar. Weather: Paradise SNOTEL (1,563 m).")
    open(os.path.join(TR, "snout_events.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "snout_events.json"), "w"), indent=1, default=float)
    print("\n".join(T))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["relocate", "report"])
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    relocate(a.procs) if a.step == "relocate" else report()
