"""Is the 2022 su step an RCS effect? The pair count of pair_trend.py repeated for other station pairs, and the RCS
amplitude against its neighbours over time.

  pairs:  events both stations detected (catalog_v2 `stations`), on days both are usable and LO2 is usable, size from
          the LO2 log amplitude (la_LO2 >= the completeness cut, as the RCS+LO2 count), label = sum_prob over the two
          stations' v13 rows. Pairs with RCS against pairs without it: if only pairs with RCS step down after the
          RCS outage (Nov 2021 - Sep 2022), the step is RCS.
  gain:   per quarter, the median log10 amplitude ratio RCS/LO2, RCS/STAR and STAR/LO2 for PNSN eq within 20 km
          (a source-independent check of a gain change), and the share of RCS's own su votes for those PNSN eq.

  ~/miniconda3/envs/surface/bin/python src/trends/pair_swap.py
Out: /data/wsd01/ak287/trends/swap_qxn.parquet (cache), data/trends/pair_swap.txt / .json
"""
import os, sys, glob, json, itertools
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from old_labels import sum_prob
from pair_trend import RELABEL

STA = ["UW.RCS", "UW.LO2", "UW.STAR", "CC.OBSR", "CC.PANH", "UW.RVC"]
PAIRS = [("UW.RCS", "UW.LO2"), ("UW.STAR", "UW.LO2"), ("CC.OBSR", "UW.LO2"), ("UW.RCS", "UW.STAR"), ("UW.RCS", "CC.OBSR"),
         ("UW.STAR", "CC.OBSR")]
CACHE = "/data/wsd01/ak287/trends/swap_qxn.parquet"
PRE, POST = (2020, 2021), (2022, 2025)


def one(d):
    f = os.path.join(d, "qxn.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 50:
        return None
    q = pd.read_csv(f, usecols=["id", "station", "model", "amp", "snr_db", "p_eq", "p_px", "p_su"])
    return q[(q.model == "v13") & q.station.isin(STA)].drop(columns="model")


def main():
    if not os.path.exists(CACHE):
        with Pool(16) as p:
            parts = [x for x in p.imap(one, sorted(glob.glob(os.path.join(RELABEL, "20*"))), chunksize=20) if x is not None]
        pd.concat(parts, ignore_index=True).to_parquet(CACHE, index=False)
    Q = pd.read_parquet(CACHE)
    st = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    det = st.set_index("id").stations.fillna("").str.split(",")
    E = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet")[["id", "day"]]
    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet", columns=["id", "station", "amp"])
    A = A[A.station.astype(str) == "UW.LO2"]
    E = E.merge(A.assign(la=np.log10(A.amp.astype(float)))[["id", "la"]], on="id")
    cut = json.load(open(os.path.join(TR, "pair_trend.json")))["lo2_cuts"]["complete"]
    E = E[E.la >= cut]
    E["dayt"] = pd.to_datetime(E.day); E["year"] = E.dayt.dt.year
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["ns"] = sd.net + "." + sd.sta
    ok = {s: set(sd[sd.usable & (sd.ns == s)].day) for s in STA}
    T, out = [f"events with la_LO2 >= {cut}: {len(E)}"], {"pairs": {}}
    T.append("\n1. su per usable day by station pair; 15-year factor | without 2025 | 2022-25 / 2020-21 | su share 2020-21 -> 2022-25")
    for a, b in PAIRS:
        days = pd.DatetimeIndex(sorted(ok[a] & ok[b] & ok["UW.LO2"]))
        nd = pd.Series(1, index=days).groupby(days.year).sum()
        ids = set(det.index[det.map(lambda s: a in s and b in s)])
        e = E[E.id.isin(ids) & E.dayt.isin(set(days))]
        q = Q[Q.id.isin(set(e.id)) & Q.station.isin([a, b])]
        n2 = q.groupby("id").station.nunique()
        L = sum_prob(q[q.id.isin(n2[n2 == 2].index)])
        e = e.merge(L[["label"]], left_on="id", right_index=True)
        yrs = [y for y in range(2010, 2026) if nd.get(y, 0) >= 60]
        r = {y: round(float(((e.label == "su") & (e.year == y)).sum() / nd[y]), 3) for y in yrs}
        f, f2 = factor(r), factor({y: v for y, v in r.items() if y < 2025})
        per = lambda yy: np.mean([r[y] for y in range(yy[0], yy[1] + 1) if y in r]) if any(y in r for y in range(yy[0], yy[1] + 1)) else np.nan
        share = lambda yy: float((e.label[e.year.between(*yy)] == "su").mean())
        o = dict(rate=r, f=f, no2025=f2, step=round(float(per(POST) / per(PRE)), 2), share_pre=round(share(PRE), 2), share_post=round(share(POST), 2),
                 n=len(e), days=int(len(days)))
        out["pairs"][f"{a}+{b}"] = o
        T.append(f"  {a}+{b:8s} n={len(e):5d} days={len(days)}: x{f['f']} [{f['lo']}-{f['hi']}] | x{f2['f']} | step x{o['step']} | share {o['share_pre']} -> {o['share_post']}")
        T.append("      " + " ".join(f"{y % 100:02d}:{v}" for y, v in r.items()))

    # 2. gain: amplitude ratios on PNSN eq <= 20 km
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "dist", "cat_id"])
    p = p[(p.etype == "eq") & (p.dist <= 20) & p.cat_id.notna()].drop_duplicates("cat_id")
    p["q"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.tz_localize(None).dt.to_period("Q")
    W = Q[Q.id.isin(set(p.cat_id))].pivot_table(index="id", columns="station", values="amp", aggfunc="first")
    V = Q[Q.id.isin(set(p.cat_id))].assign(su=lambda x: x[["p_eq", "p_px", "p_su"]].to_numpy().argmax(1) == 2)
    V = V.pivot_table(index="id", columns="station", values="su", aggfunc="first")
    W = np.log10(W.astype(float)).join(p.set_index("cat_id").q)
    T.append("\n2. PNSN eq <= 20 km, per half-year: median log10 amplitude ratio (n) and the share of own-station su votes")
    rat = [("UW.RCS", "UW.LO2"), ("UW.RCS", "UW.STAR"), ("UW.STAR", "UW.LO2")]
    W["h"] = W.q.map(lambda x: f"{x.year}H{1 if x.quarter <= 2 else 2}")
    V = V.join(W.h)
    out["gain"] = {}
    for h, g in W.groupby("h"):
        if h < "2018H1":
            continue
        o = {f"{a[3:]}/{b[3:]}": (round(float((g[a] - g[b]).median()), 2), int((g[a] - g[b]).notna().sum())) for a, b in rat if a in g and b in g}
        vv = V[V.h == h]
        o.update({f"su_vote_{s[3:]}": round(float(vv[s].dropna().astype(float).mean()), 2) for s in ["UW.RCS", "UW.LO2", "UW.STAR"] if s in vv})
        out["gain"][h] = o
        T.append(f"  {h}: " + "  ".join(f"{k} {v[0]:+.2f} ({v[1]})" if isinstance(v, tuple) else f"{k} {v}" for k, v in o.items()))
    open(os.path.join(TR, "pair_swap.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "pair_swap.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
