"""Is there a su trend in any part of the data once the measurement effects are out (su_budget.py step 3: no v13
training events, no noisy LO2 days, no degraded RCS months)? The cleaned RCS + LO2 trend count split by
  size:    LO2 log amplitude above the completeness cut, in thirds (small / medium / large),
  side:    fixed-network location (the 2010 stations only, fixed_loc.py, so the 2022 network growth cannot move
           events) in the sectors of sectors.py, plus summit (< 1.5 km) and far (> 9 km),
  season:  DJF / MAM / JJA / SON.
Per group: su per usable day by year, the 15-year factor with its 90% range (bootstrap over years), and
2022-25 / 2018-21. With ~15 groups, about one is expected to look 'significant' at 90% by chance alone.

  ~/miniconda3/envs/surface/bin/python src/trends/su_subsets.py
Out: data/trends/su_subsets.txt / .json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from drift_review import events
from decline_when import usable_days
from sectors import sector, SECTORS
from su_budget import seen_mask

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def cleaned():
    """The su_budget step-3 trend count: su events S and usable days D, without v13 training events, noisy LO2 days
    and degraded RCS months."""
    noisy = pd.read_csv(os.path.join(TR, "..", "station_qc", "lo2_noisy_days.csv")).set_index("day").above_db > 5
    vm = pd.read_csv(os.path.join(TR, "vote_months.csv"))
    bad = set(vm.month[(vm.station == "UW.RCS") & (vm.n >= 30) & (vm.su < 0.75)])
    E, cut = events()
    E = E[E.year <= 2025].merge(pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet", columns=["id", "t"]), on="id")
    E["d"] = E.day.astype(str).str[:10]
    E = E[~seen_mask(pd.to_datetime(E.t).astype("int64").to_numpy() / 1e9) & ~E.d.map(noisy).fillna(False) & ~E.d.str[:7].isin(bad)]
    S = E[E.label == "su"].copy()
    days = usable_days(); days = days[days.year <= 2025]
    D = pd.DataFrame(dict(d=days.strftime("%Y-%m-%d"), year=days.year, month=days.month))
    D = D[~D.d.map(noisy).fillna(False) & ~D.d.str[:7].isin(bad)]
    return S, D, cut


def main():
    S, D, cut = cleaned()
    F = pd.read_csv("/data/wsd01/ak287/trends/fixed_loc/all.csv", usecols=["id", "lat", "lon"])
    S = S.merge(F, on="id", how="left")
    S["side"], S["r_km"] = sector(S.lat, S.lon)
    S["side"] = S.side.fillna("unlocated")
    q = np.quantile(S.la, [1 / 3, 2 / 3])
    S["size"] = np.select([S.la < q[0], S.la < q[1]], ["small", "medium"], "large")
    S["season"] = pd.to_datetime(S.d).dt.month.map(SEASON)
    D["season"] = D.month.map(SEASON)
    T = [f"cleaned su events {len(S)} on {len(D)} usable days; LO2 log-amplitude thirds at {q[0]:.2f}, {q[1]:.2f} (cut {cut}); "
         f"fixed-network location for {S.lat.notna().mean():.0%}",
         "group: 15-year factor [90% range] | 2022-25 / 2018-21 | su/day by year (2014 on)"]
    out = {}

    def row(name, s, d):
        nd = d.groupby("year").size()
        r = {int(y): float((s.year == y).sum() / nd[y]) for y in nd.index if nd[y] >= 30}
        r = {y: v for y, v in r.items() if v > 0}
        f = factor(r)
        m = lambda a, b: np.mean([r[y] for y in range(a, b + 1) if y in r])
        o = dict(f=f, recent=round(m(2022, 2025) / m(2018, 2021), 2), n=len(s), rate={y: round(v, 3) for y, v in r.items()})
        sig = " *" if f and (f["hi"] < 1 or f["lo"] > 1) else ""
        out[name] = o
        T.append(f"  {name:22s} x{f['f']} [{f['lo']}-{f['hi']}]{sig} | x{o['recent']:.2f} | n={len(s):5d}  " +
                 " ".join(f"{y % 100:02d}:{v:.2f}" for y, v in r.items() if y >= 2014))

    row("all", S, D)
    T.append("\nsize (LO2 amplitude thirds)")
    for k in ["small", "medium", "large"]:
        row(f"size {k}", S[S["size"] == k], D)
    T.append("\nside (fixed 2010-station locations)")
    for k in [s[0] for s in SECTORS] + ["summit", "far", "unlocated"]:
        row(f"side {k}", S[S.side == k], D)
    T.append("\nseason (per usable day of that season)")
    for k in ["DJF", "MAM", "JJA", "SON"]:
        row(f"season {k}", S[S.season == k], D[D.season == k])
    T.append("\n* = 90% range excludes no change")
    open(os.path.join(TR, "su_subsets.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "su_subsets.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
