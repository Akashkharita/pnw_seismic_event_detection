"""Where do the 2022-25 RCS + LO2 events come from? The counted pair events (drift_review.events) per usable pair day,
2018-21 against 2022-25, split by label (su, eq, px) and by
  hour:     local time of day (night 22-06, day 09-17, the rest); human or wind noise peaks in the day,
  weekday:  Mon-Fri against Sat-Sun (people on the mountain at weekends),
  distance: best location from the summit (onset median, else centroid median; src/locate), unlocated apart,
  PNSN:     matched to a PNSN analyst event (eq, su, other) or not (validate/matches_pnsn.csv),
  swarms:   the share of each label's events on its 10 busiest days.
If the su lost and the px/eq gained sit in the same bins (same time of day, same place, not in PNSN), the same kind of
event changed label; if the gain is PNSN eq or bunched on a few days, the mountain made more of them.

  ~/miniconda3/envs/surface/bin/python src/trends/extra_events.py
Out: data/trends/extra_events.txt / .json; /data/wsd01/ak287/trends/pair_locs.parquet (cache)
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR
from drift_review import events
from decline_when import usable_days

SUMMIT = (46.85194, -121.76009)
LOC = "/data/wsd01/ak287/locate/days"
CACHE = "/data/wsd01/ak287/trends/pair_locs.parquet"
ERA = {"2018-21": (2018, 2021), "2022-25": (2022, 2025)}
LAB = ["su", "eq", "px"]
km = lambda lat, lon: np.hypot((lon - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0])), (lat - SUMMIT[0]) * 110.57)


def one(day):
    f = os.path.join(LOC, day, "locations.csv")
    if not os.path.exists(f):
        return None
    c = ["id", "onset_median_lat", "onset_median_lon", "centroid_median_lat", "centroid_median_lon"]
    return pd.read_csv(f, usecols=c)


def locs(days):
    if os.path.exists(CACHE):
        return pd.read_parquet(CACHE)
    with Pool(16) as p:
        L = pd.concat([x for x in p.imap(one, days, chunksize=10) if x is not None], ignore_index=True)
    L["how"] = np.where(L.onset_median_lat.notna(), "onset", np.where(L.centroid_median_lat.notna(), "centroid", "none"))
    L["lat"] = L.onset_median_lat.fillna(L.centroid_median_lat)
    L["lon"] = L.onset_median_lon.fillna(L.centroid_median_lon)
    L = L[["id", "how", "lat", "lon"]].drop_duplicates("id")
    L.to_parquet(CACHE, index=False)
    return L


def table(E, nd, col, order, T, out, name):
    """su/eq/px per usable day in each bin of col, per era, and the 2022-25 / 2018-21 change."""
    T.append(f"\n{name}: per usable day, 2018-21 -> 2022-25 (change); last column = change of all three together")
    out[name] = {}
    for b in order:
        o, s = {}, []
        for c in LAB:
            r = [((E.label == c) & (E[col] == b) & (E.era2 == e)).sum() / nd[e] for e in ERA]
            o[c] = [round(float(r[0]), 3), round(float(r[1]), 3)]
            s.append(f"{c} {r[0]:.2f}->{r[1]:.2f} (x{r[1] / r[0]:.2f})" if r[0] else f"{c} {r[0]:.2f}->{r[1]:.2f}")
        a = [sum(o[c][i] for c in LAB) for i in (0, 1)]
        o["all"] = a
        out[name][str(b)] = o
        T.append(f"  {str(b):10s} " + "  ".join(s) + f"   | all {a[0]:.2f}->{a[1]:.2f} (x{a[1] / a[0]:.2f})" if a[0] else "")


def main():
    E, cut = events()
    days = usable_days()
    E = E[E.year.between(2018, 2025)].copy()
    E["era2"] = np.where(E.year <= 2021, "2018-21", "2022-25")
    nd = {e: int(((days.year >= a) & (days.year <= b)).sum()) for e, (a, b) in ERA.items()}
    S = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet", columns=["id", "t"])
    E = E.merge(S, on="id", how="left")
    lt = pd.to_datetime(E.t).dt.tz_localize("UTC").dt.tz_convert("America/Los_Angeles")
    h = lt.dt.hour
    E["hour"] = np.select([(h >= 22) | (h < 6), (h >= 9) & (h < 17)], ["night", "day"], "dawn/dusk")
    E["week"] = np.where(lt.dt.dayofweek >= 5, "weekend", "weekday")
    L = locs(sorted(set(E.day.astype(str))))
    E = E.merge(L, on="id", how="left")
    d = km(E.lat, E.lon)
    E["dist"] = np.select([E.lat.isna(), d < 2, d < 5, d < 10], ["unlocated", "<2 km", "2-5 km", "5-10 km"], ">10 km")
    P = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["etype", "cat_id"]).dropna()
    P = P.drop_duplicates("cat_id").set_index("cat_id").etype
    E["pnsn"] = E.id.map(P).map(lambda x: x if x in ("eq", "su") else ("other" if isinstance(x, str) else "none"))
    T = [f"counted RCS+LO2 events 2018-25 (la_LO2 >= {cut}): {len(E)}; usable pair days " + ", ".join(f"{k} {v}" for k, v in nd.items()),
         "events: " + ", ".join(f"{e} " + " ".join(f"{c} {((E.era2 == e) & (E.label == c)).sum()}" for c in LAB) for e in ERA)]
    out = {"n_days": nd}
    for col, order in [("hour", ["night", "dawn/dusk", "day"]), ("week", ["weekday", "weekend"]),
                       ("dist", ["<2 km", "2-5 km", "5-10 km", ">10 km", "unlocated"]), ("pnsn", ["eq", "su", "other", "none"])]:
        if col == "week":   # weekend days are 2/7 of days; show per weekday-day and per weekend-day
            for e, (a, b) in ERA.items():
                dd = days[(days.year >= a) & (days.year <= b)]
                out.setdefault("week_days", {})[e] = {"weekday": int((dd.dayofweek < 5).sum()), "weekend": int((dd.dayofweek >= 5).sum())}
            T.append("\nweek: per usable day of that kind")
            out["week"] = {}
            for b in order:
                s = []
                for c in LAB:
                    r = [((E.label == c) & (E.week == b) & (E.era2 == e)).sum() / out["week_days"][e][b] for e in ERA]
                    out["week"].setdefault(b, {})[c] = [round(float(x), 3) for x in r]
                    s.append(f"{c} {r[0]:.2f}->{r[1]:.2f} (x{r[1] / r[0]:.2f})")
                T.append(f"  {b:10s} " + "  ".join(s))
            continue
        table(E, nd, col, order, T, out, col)
    T.append("\nswarms: share of the label's events on its 10 busiest days, and the busiest day")
    out["swarm"] = {}
    for e in ERA:
        for c in LAB:
            g = E[(E.era2 == e) & (E.label == c)].groupby("day").size().sort_values(ascending=False)
            out["swarm"][f"{e} {c}"] = dict(top10=round(float(g.head(10).sum() / g.sum()), 3), day=str(g.index[0]), n=int(g.iloc[0]))
            T.append(f"  {e} {c}: top-10 days {g.head(10).sum() / g.sum():.3f}; busiest {g.index[0]} ({g.iloc[0]})")
    T.append("\nlocated share by method, per era and label")
    for e in ERA:
        T.append(f"  {e}: " + "  ".join(f"{c} " + "/".join(f"{x} {((E.era2 == e) & (E.label == c) & (E.how == x)).mean() / ((E.era2 == e) & (E.label == c)).mean():.2f}"
                                                      for x in ["onset", "centroid"]) for c in LAB))
    open(os.path.join(TR, "extra_events.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "extra_events.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
