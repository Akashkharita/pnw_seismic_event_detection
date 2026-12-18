"""Step 3 of the trend work: the old-network counts of sizes.py, recounted with the Z-only old-site labels of
old_labels.py instead of the all-network labels, plus the checks that the new labels do not drift.

  (a) label accuracy against PNSN labels (eq within 20 km, px, su) per era, old-site vs all-network labels;
  (b) per year rate (old-network rule, days all 4 old sites usable) per class and size cut, and the 15-year factor
      exp(15 * slope of log rate) with a 90% bootstrap range over years;
  (c) the earthquake control: our eq (old labels) against PNSN M >= 1 within 20 km, and the su share of all events.

  ~/miniconda3/envs/surface/bin/python src/trends/old_trend.py
Out: data/trends/old_trend.txt, old_trend.json
"""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
TR = os.path.join(REPO, "data", "trends")
SITE = {"UW.RCS": "RCS", "UW.RER": "RER", "UW.FMW": "FMW", "UW.LO2": "LON", "UW.LON": "LON"}
K_OLD, MIN_FULL = 3, 60
CUTS = [None, -6.85, -6.6, -6.35]
CLS = ["su", "eq", "px"]
ERAS = {"2010-17": (2010, 2017), "2018-21": (2018, 2021), "2022-25": (2022, 2025)}   # FMW 3-comp 2018, RER 2022


def factor(rates, B=2000):
    """15-year factor of a {year: rate} series and its 90% range (bootstrap over years)."""
    y = np.array([k for k, v in rates.items() if v]); r = np.log([rates[k] for k in y])
    if len(y) < 5:
        return None
    f = lambda s: round(float(np.exp(15 * s)), 2)
    rng, bs = np.random.default_rng(0), []
    for _ in range(B):
        i = rng.choice(len(y), len(y))
        if len(set(y[i])) > 2:
            bs.append(np.polyfit(y[i], r[i], 1)[0])
    return dict(f=f(np.polyfit(y, r, 1)[0]), lo=f(np.percentile(bs, 5)), hi=f(np.percentile(bs, 95)))


def old_rule():
    """(E all sized events with old-site labels and n_old, O the old-rule events on full days, full days)."""
    E = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet")
    N = pd.read_csv("/data/wsd01/ak287/trends/old_labels/labels.csv")[["id", "label", "n_sta", "score", "label_3c"]]
    E = E.merge(N.rename(columns={"label": "old_label", "n_sta": "old_n"}), on="id", how="left")
    st = pd.read_csv(os.path.join(REPO, "data", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    st["n_old"] = st.stations.fillna("").map(lambda x: len({SITE[k] for k in x.split(",") if k in SITE}))
    E = E.merge(st[["id", "n_old"]], on="id", how="left").fillna({"n_old": 0})
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["site"] = (sd.net + "." + sd.sta).map(SITE)
    nf = sd[sd.usable & sd.site.notna()].groupby("day").site.nunique()
    full = pd.DatetimeIndex(sorted(nf[nf == 4].index))
    E["dayt"] = pd.to_datetime(E.day); E["year"] = E.dayt.dt.year
    O = E[(E.n_old >= K_OLD) & E.dayt.isin(full)]
    return E, O, full


def main():
    E, O, full = old_rule()
    yrs = list(range(2010, 2026))
    fdy = pd.Series(1, index=full).groupby(full.year).sum().reindex(yrs, fill_value=0)
    ok_y = [y for y in yrs if fdy[y] >= MIN_FULL]
    rate = lambda x: {y: (round(float((x.year == y).sum() / fdy[y]), 3) if y in ok_y else None) for y in yrs}
    T = [f"Old-network rule events: {len(O)}; with an old-site label: {O.old_label.notna().sum()}"]

    # (a) label accuracy vs PNSN, per era
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    p = p[p.cat_id.notna() & ((p.cls != "eq") | (p.dist <= 20))][["cat_id", "cls", "t"]].rename(columns={"cat_id": "id"})
    P = p.merge(E[E.n_old >= K_OLD][["id", "label", "old_label", "year"]], on="id").dropna(subset=["old_label"])
    acc = {}
    T.append("\n(a) label vs PNSN (old-rule events): recall per class, all-network label -> old-site Z-only label")
    for era, (a, b) in ERAS.items():
        g = P[P.year.between(a, b)]
        acc[era] = {c: dict(n=int((g.cls == c).sum()), all=round(float((g.label[g.cls == c] == c).mean()), 3) if (g.cls == c).any() else None,
                            old=round(float((g.old_label[g.cls == c] == c).mean()), 3) if (g.cls == c).any() else None) for c in CLS}
        T.append(f"  {era}: " + "  ".join(f"{c} n={v['n']} {v['all']} -> {v['old']}" for c, v in acc[era].items()))
        T.append("    old-site confusion (rows PNSN):\n" + pd.crosstab(g.cls, g.old_label).to_string())

    # (b) rates and factors
    rates, fac = {}, {}
    T.append("\n(b) per day (old rule), old-site labels; 15-year factor [90% range]")
    for cu in CUTS:
        x = O[O.S >= (cu if cu is not None else -99)]
        k = str(cu)
        rates[k] = {c: rate(x[x.old_label == c]) for c in CLS}
        rates[k]["all"] = rate(x)
        rates[k]["su_all_net"] = rate(x[x.label == "su"])
        fac[k] = {c: factor(v) for c, v in rates[k].items()}
        T.append(f"  S >= {cu}: " + "  ".join(f"{c} x{v['f']} [{v['lo']}-{v['hi']}]" for c, v in fac[k].items() if v))

    # (c) earthquake control and su share
    q = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    q = q[(q.etype == "eq") & (q.dist <= 20) & (q.mag >= 1)].copy()
    q["dayt"] = pd.to_datetime(q.t, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
    q = q[q.dayt.isin(full)]; q["year"] = q.dayt.dt.year
    pn = {y: (round(float((q.year == y).sum() / fdy[y]), 3) if y in ok_y else None) for y in yrs}
    x = O[O.S >= -6.6]
    share = {y: dict(all_net=round(float((x.label[x.year == y] == "su").mean()), 3), old=round(float((x.old_label[x.year == y] == "su").mean()), 3))
             for y in ok_y}
    ctl = dict(pnsn=pn, pnsn_factor=factor(pn), ours_old=rates["-6.6"]["eq"], ours_old_factor=fac["-6.6"]["eq"], su_share=share)
    T.append(f"\n(c) eq control, S >= -6.6: PNSN M>=1 x{ctl['pnsn_factor']}; our eq (old labels) x{ctl['ours_old_factor']}")
    T.append("  su share per year (all-network -> old-site): " + " ".join(f"{y}:{v['all_net']}->{v['old']}" for y, v in share.items()))
    T.append("\n(d) how the 4 stations' label changes with Z only (rows 3-comp rule on the same stations, cols Z only):\n"
             + pd.crosstab(O.label_3c, O.old_label).to_string())
    open(os.path.join(TR, "old_trend.txt"), "w").write("\n".join(T))
    json.dump(dict(acc=acc, rates=rates, factors=fac, control=ctl, ok_years=ok_y), open(os.path.join(TR, "old_trend.json"), "w"),
              default=lambda o: None if o != o else (int(o) if isinstance(o, np.integer) else float(o)))
    print("\n".join(T))


if __name__ == "__main__":
    main()
