"""When, and in which season, did the RCS + LO2 su count drop, and does PNSN see it?

  1. timing: the counted pair events (drift_review.events) per usable day, by month: su, eq, px and the su share.
     A single step in log su rate is fitted at every month (day-weighted least squares) to find where it fits best,
     and compared with a straight line in time (a gradual fade) by the residual sum of squares.
  2. PNSN: analyst su within 20 km of the summit per year and per usable pair day (PNSN effort grows a lot until 2020,
     so only 2020-2025 is a fair comparison), next to our su per day in the same years.
  3. season: su per usable day by season (DJF, MAM, JJA, SON), 2010-21 against 2022-25.

  ~/miniconda3/envs/surface/bin/python src/trends/decline_when.py
Out: data/trends/decline_when.txt / .json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR
from pair_trend import PAIR
from drift_review import events

SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def usable_days():
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["ns"] = sd.net + "." + sd.sta
    u = sd[sd.usable & sd.ns.isin(PAIR)].groupby("day").ns.nunique()
    return pd.DatetimeIndex(sorted(u[u == 2].index))


def step_fit(m):
    """m: monthly frame with columns days, su (counts). Best single step in log rate, and a linear-trend fit."""
    m = m[m.days >= 10]
    y, w = np.log((m.su + 0.5) / m.days).to_numpy(), m.days.to_numpy()
    t = np.arange(len(m))
    best = None
    for k in range(12, len(m) - 12):
        a, b = np.average(y[:k], weights=w[:k]), np.average(y[k:], weights=w[k:])
        sse = float(np.sum(w[:k] * (y[:k] - a) ** 2) + np.sum(w[k:] * (y[k:] - b) ** 2))
        if best is None or sse < best[0]:
            best = (sse, k, a, b)
    p = np.polyfit(t, y, 1, w=np.sqrt(w))
    sse_lin = float(np.sum(w * (y - np.polyval(p, t)) ** 2))
    sse_flat = float(np.sum(w * (y - np.average(y, weights=w)) ** 2))
    sse, k, a, b = best
    return dict(month=str(m.index[k]), ratio=round(float(np.exp(b - a)), 2), sse_step=round(sse, 1), sse_line=round(sse_lin, 1),
                sse_flat=round(sse_flat, 1), line_15yr=round(float(np.exp(p[0] * 12 * 15)), 2), n_months=len(m))


def main():
    E, cut = events()
    days = usable_days()
    E["month"] = E.dayt.dt.to_period("M")
    nd = pd.Series(1, index=days).groupby(days.to_period("M")).sum()
    M = pd.DataFrame({c: E[E.label == c].groupby("month").size() for c in ["su", "eq", "px"]}).reindex(nd.index).fillna(0)
    M["days"] = nd
    M = M[M.index.year <= 2025]
    T, out = [f"counted RCS+LO2 events {len(E)} (la_LO2 >= {cut}); usable pair days {len(days)}"], {}

    # 1. timing
    sf = step_fit(M)
    out["step"] = sf
    T.append(f"\n1. timing. Best single step in su per day: at {sf['month']}, after/before x{sf['ratio']} "
             f"(weighted SSE: step {sf['sse_step']}, straight line {sf['sse_line']} [15-yr x{sf['line_15yr']}], flat {sf['sse_flat']}; {sf['n_months']} months)")
    for c in ["eq", "px"]:
        s2 = step_fit(M.assign(su=M[c]))
        out[f"step_{c}"] = s2
        T.append(f"   same fit for {c}: at {s2['month']}, x{s2['ratio']}")
    q = M.groupby(M.index.asfreq("Q")).sum()
    q = q[q.days >= 20]
    out["quarter"] = {str(k): dict(days=int(r["days"]), su=round(r["su"] / r["days"], 2), eq=round(r["eq"] / r["days"], 2), px=round(r["px"] / r["days"], 2),
                                   share=round(r["su"] / max(r["su"] + r["eq"] + r["px"], 1), 2)) for k, r in q.iterrows()}
    T.append("   per quarter from 2020 (days, su/day, eq/day, px/day, su share):")
    T += [f"     {k}: {v['days']:3d} d  su {v['su']:.2f}  eq {v['eq']:.2f}  px {v['px']:.2f}  share {v['share']:.2f}"
          for k, v in out["quarter"].items() if k >= "2020Q1"]
    out["monthly"] = {str(k): dict(days=int(r["days"]), su=int(r["su"]), eq=int(r["eq"]), px=int(r["px"])) for k, r in M.iterrows()}

    # 2. PNSN
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "dist"])
    p["tt"] = pd.to_datetime(p.t, utc=True, format="ISO8601"); p["day"] = p.tt.dt.tz_localize(None).dt.normalize()
    p = p[(p.etype == "su") & (p.dist <= 20)].drop_duplicates("evid")
    p_on = p[p.day.isin(days)]
    yrs = range(2010, 2026)
    ndy = pd.Series(1, index=days).groupby(days.year).sum()
    out["pnsn"] = {}
    T.append("\n2. PNSN analyst su <= 20 km: all days | per usable pair day | our pair su per usable day")
    for y in yrs:
        a, b = int((p.tt.dt.year == y).sum()), int((p_on.day.dt.year == y).sum())
        ours = float((E[(E.label == "su") & (E.year == y)].shape[0]) / ndy.get(y, np.nan))
        out["pnsn"][y] = dict(all=a, per_day=round(b / ndy.get(y, np.nan), 3), ours=round(ours, 2))
        T.append(f"   {y}: {a:4d} | {out['pnsn'][y]['per_day']:.3f} | {ours:.2f}")
    pre, post = [out["pnsn"][y]["per_day"] for y in (2020, 2021)], [out["pnsn"][y]["per_day"] for y in (2022, 2023, 2024, 2025)]
    o_pre, o_post = [out["pnsn"][y]["ours"] for y in (2020, 2021)], [out["pnsn"][y]["ours"] for y in (2022, 2023, 2024, 2025)]
    out["pnsn_ratio"] = dict(pnsn=round(np.mean(post) / np.mean(pre), 2), ours=round(np.mean(o_post) / np.mean(o_pre), 2))
    T.append(f"   2022-25 / 2020-21: PNSN x{out['pnsn_ratio']['pnsn']}, ours x{out['pnsn_ratio']['ours']}")

    # 3. season
    E["season"] = E.dayt.dt.month.map(SEASON)
    ds = pd.Series(days.month.map(SEASON), index=days)
    T.append("\n3. season: su per usable day, 2010-21 | 2022-25 | ratio   (eq and px ratios for comparison)")
    out["season"] = {}
    for s in ["DJF", "MAM", "JJA", "SON"]:
        r = {}
        for c in ["su", "eq", "px"]:
            v = []
            for a, b in [(2010, 2021), (2022, 2025)]:
                n_d = int(((ds == s) & (ds.index.year >= a) & (ds.index.year <= b)).sum())
                n_e = int(((E.label == c) & (E.season == s) & E.year.between(a, b)).sum())
                v.append(n_e / n_d if n_d else np.nan)
            r[c] = dict(early=round(v[0], 2), late=round(v[1], 2), ratio=round(v[1] / v[0], 2))
        out["season"][s] = r
        T.append(f"   {s}: su {r['su']['early']:.2f} | {r['su']['late']:.2f} | x{r['su']['ratio']}    eq x{r['eq']['ratio']}  px x{r['px']['ratio']}")
    open(os.path.join(TR, "decline_when.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "decline_when.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
