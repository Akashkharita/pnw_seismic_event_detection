"""Recount the RCS + LO2 su trend without the days on which LO2's 1-2 Hz background noise is raised (C44: v13 at LO2
then calls su px). Noise per day from lo2_noise_days.py: the quiet background (20th percentile over 10-minute windows)
in 1-2 Hz, as the excess over 2-5 Hz (the narrow 1-2 Hz hum, not broadband noise). A day is noisy when the excess is
more than K dB above its 2010-25 median.
  1. noisy-day share per year (usable pair days),
  2. on all counted events: the su share on quiet vs noisy days (does the noise move the catalog labels?), and the
     pair recall of PNSN su <= 20 km on quiet vs noisy days,
  3. su per usable day by year on quiet days only; the 15-year factor and 2022-25 against 2021 and 2020-21, for K =
     3, 5 and 8 dB, next to all days.

  ~/miniconda3/envs/surface/bin/python src/trends/lo2_noisy_recount.py
Out: data/trends/lo2_noisy_recount.txt / .json; data/station_qc/lo2_noisy_days.csv (K = 5 dB)
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from old_labels import sum_prob
from pair_trend import CACHE as QCACHE
from drift_review import events
from decline_when import usable_days

NOISE = "/data/wsd01/ak287/trends/noise_days.csv"
KS = [3, 5, 8]


def main():
    N = pd.read_csv(NOISE)
    N = N[(N.station == "UW.LO2") & (N.n_win >= 36)].copy()
    N["excess"] = N["p20_1-2"] - N["p20_2-5"]
    base = N.excess.median()
    N["above"] = N.excess - base
    N["day"] = pd.to_datetime(N.day)
    above = N.set_index("day").above
    days = usable_days()
    days = days[days.year <= 2025]
    a = above.reindex(days)
    T = [f"LO2 days with noise: {len(N)}; 1-2 Hz excess over 2-5 Hz, median {base:.1f} dB; usable pair days {len(days)}, "
         f"with a noise value {a.notna().mean():.3f}"]
    out = dict(base=base)
    T.append("\n1. share of usable pair days that are noisy, by year (K = 3 / 5 / 8 dB)")
    out["noisy_share"] = {}
    for y in range(2010, 2026):
        s = a[a.index.year == y]
        if len(s) < 60:
            continue
        v = [round(float((s > k).mean()), 3) for k in KS]
        out["noisy_share"][y] = v
        T.append(f"  {y}: {len(s):3d} d  " + "  ".join(f"{x:.2f}" for x in v) + f"   median excess {s.median():+.1f} dB")
    pd.DataFrame({"day": N.day.dt.strftime("%Y-%m-%d"), "above_db": N.above.round(2), "noisy": N.above > 5}).to_csv(
        os.path.join(TR, "..", "station_qc", "lo2_noisy_days.csv"), index=False)

    E, cut = events()
    E = E[E.year <= 2025].copy()
    E["above"] = E.dayt.map(above)
    T.append("\n2. su share of the counted pair events on quiet vs noisy days (K = 5), by era")
    for era, g in E.groupby(np.where(E.year <= 2021, "2010-21", "2022-25")):
        q, n = g[g.above <= 5], g[g.above > 5]
        T.append(f"  {era}: quiet {(q.label == 'su').mean():.2f} (n={len(q)})  noisy {(n.label == 'su').mean():.2f} (n={len(n)})  "
                 f"px share quiet {(q.label == 'px').mean():.2f} noisy {(n.label == 'px').mean():.2f}")
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "dist", "cat_id", "year"])
    p = p[(p.dist <= 20) & (p.etype == "su") & p.cat_id.notna() & (p.year <= 2025)].drop_duplicates("evid")
    p["day"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
    p = p[p.day.isin(set(days))]
    Q = pd.read_parquet(QCACHE); Q = Q[Q.id.isin(set(p.cat_id))]
    n2 = Q.groupby("id").station.nunique()
    p["pair"] = p.cat_id.map(sum_prob(Q[Q.id.isin(n2[n2 == 2].index)]).label)
    p["above"] = p.day.map(above)
    p = p[p.pair.notna() & p.above.notna()]
    r = {k: dict(quiet=round(float((p.pair[p.above <= k] == "su").mean()), 3), n_quiet=int((p.above <= k).sum()),
                 noisy=round(float((p.pair[p.above > k] == "su").mean()), 3), n_noisy=int((p.above > k).sum())) for k in KS}
    out["pnsn_pair_recall"] = r
    T.append("   pair recall of PNSN su: " + "; ".join(f"K={k}: quiet {v['quiet']:.2f} (n={v['n_quiet']}), noisy {v['noisy']:.2f} (n={v['n_noisy']})" for k, v in r.items()))

    T.append("\n3. su per usable day by year, quiet days only; 15-year factor [90%] | 2022-25 / 2021 | 2022-25 / 2020-21 | 2022-25 / 2010-19")
    out["trend"] = {}
    for name, keep in [("all days", a.index), *[(f"quiet K={k}", a.index[(a <= k).to_numpy()]) for k in KS]]:
        keep = pd.DatetimeIndex(keep)
        nd = pd.Series(1, index=keep).groupby(keep.year).sum()
        e = E[E.dayt.isin(set(keep)) & (E.label == "su")]
        rr = {int(y): round(float((e.year == y).sum() / nd[y]), 3) for y in nd.index if nd[y] >= 60}
        f = factor(rr)
        m = lambda a_, b_: np.mean([rr[y] for y in range(a_, b_ + 1) if y in rr])
        o = dict(rate=rr, f=f, vs2021=round(m(2022, 2025) / rr[2021], 2) if 2021 in rr else None,
                 vs2020_21=round(m(2022, 2025) / m(2020, 2021), 2), vs2010_19=round(m(2022, 2025) / m(2010, 2019), 2))
        out["trend"][name] = o
        T.append(f"  {name:10s} x{f['f']} [{f['lo']}-{f['hi']}] | x{o['vs2021']} | x{o['vs2020_21']} | x{o['vs2010_19']}   "
                 + " ".join(f"{y % 100:02d}:{v:.2f}" for y, v in rr.items()))
    open(os.path.join(TR, "lo2_noisy_recount.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "lo2_noisy_recount.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
