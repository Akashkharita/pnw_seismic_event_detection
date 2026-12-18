"""Is v13 equally good in every year on events it never saw? PNSN analyst events within 20 km of the summit that are
in the catalog (validate/matches_pnsn.csv, cat_id), split into seen (in v13's training: PNW-ML evid, or any training
onset in origin-30 .. origin+90 s, which also catches summit_su; only onset years <= 2020, as train.py holds out 2021+ as test) and unseen. Per year and analyst type (su, px, eq),
the share the labeller puts in the analyst's class:
  final:  the final catalog label (v13, all stations, /data/wsd01/ak287/final/labels.pkl),
  pair:   sum_prob over the RCS and LO2 v13 rows (the trend's label; events with both rows),
  v3:     the catalog_v2 label (v3 detector votes, for comparison).
Flat unseen recall across the years means the labels are stable and the out-of-training count (C41) is enough.

  ~/miniconda3/envs/surface/bin/python src/trends/v13_recall.py
Out: data/trends/v13_recall.txt / .json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from old_labels import sum_prob
from pair_trend import CACHE as QCACHE

TRAIN = "/data/wsd01/ak287/quakexnet_retrain_vel_summit"


def main():
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "t", "dist", "cat_id", "year"])
    p = p[(p.dist <= 20) & p.etype.isin(["su", "px", "eq"]) & (p.year <= 2025)].drop_duplicates("evid")
    tr = pd.read_csv(os.path.join(TRAIN, "events.csv"), low_memory=False, usecols=["event_id", "onset"])
    ss = pd.read_csv(os.path.join(TRAIN, "summit_su.csv"), usecols=["onset"])
    o = np.sort(pd.to_datetime(pd.concat([tr.onset, ss.onset]), utc=True, errors="coerce").dropna().astype("int64").to_numpy() / 1e9)
    t = pd.to_datetime(p.t, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9
    # train.py split: onset year >= 2021 is the test split and never trained on; so seen = in the files AND year <= 2020
    p["seen"] = (p.evid.isin(set(tr.event_id)) | (np.searchsorted(o, t + 90) > np.searchsorted(o, t - 30))) & (p.year <= 2020)
    T, out = [f"PNSN events <= 20 km, 2010-25: {len(p)}; in catalog {p.cat_id.notna().mean():.2f}; seen by v13 {p.seen.mean():.2f}"], {}
    T.append("catalog match rate by year (su): " + " ".join(f"{y % 100:02d}:{g.cat_id.notna().mean():.2f}" for y, g in p[p.etype == "su"].groupby("year")))
    p = p[p.cat_id.notna()]
    F = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "label"]].set_index("id").label
    v3 = pd.read_csv(os.path.join(TR, "..", "catalog_v2", "events.csv"), usecols=["event_id", "label"])
    v3 = v3.set_index("v2_" + v3.event_id.astype(str)).label
    Q = pd.read_parquet(QCACHE)
    Q = Q[Q.id.isin(set(p.cat_id))]
    n2 = Q.groupby("id").station.nunique()
    P2 = sum_prob(Q[Q.id.isin(n2[n2 == 2].index)]).label
    p["final"], p["pair"], p["v3"] = p.cat_id.map(F), p.cat_id.map(P2), p.cat_id.map(v3)
    for c in ["su", "px", "eq"]:
        T.append(f"\nanalyst {c}: share labelled {c}, per year. final (n) | pair (n) | v3   -- unseen ;  seen")
        out[c] = {}
        for y, g in p[p.etype == c].groupby("year"):
            o_ = {}
            s = []
            for k, h in [("unseen", g[~g.seen]), ("seen", g[g.seen])]:
                hp = h[h.pair.notna()]
                r = dict(n=len(h), final=round(float((h.final == c).mean()), 3) if len(h) else None,
                         n_pair=len(hp), pair=round(float((hp.pair == c).mean()), 3) if len(hp) else None,
                         v3=round(float((h.v3 == c).mean()), 3) if len(h) else None)
                o_[k] = r
                s.append(f"{r['final'] if r['final'] is not None else float('nan'):.2f} ({r['n']:4d}) | {r['pair'] if r['pair'] is not None else float('nan'):.2f} ({r['n_pair']:3d}) | {r['v3'] if r['v3'] is not None else float('nan'):.2f}")
            out[c][int(y)] = o_
            T.append(f"  {y}: " + "   ;  ".join(s))
        u = {y: v["unseen"]["final"] for y, v in out[c].items() if v["unseen"]["n"] >= 20}
        f = factor(u) if len(u) >= 5 else None
        m = lambda a, b: np.mean([u[y] for y in range(a, b + 1) if y in u]) if any(y in u for y in range(a, b + 1)) else np.nan
        out[f"{c} unseen final summary"] = dict(f=f, pre=m(2010, 2021), post=m(2022, 2025))
        T.append(f"  unseen final recall, years with n >= 20: mean 2010-21 {m(2010, 2021):.2f}, 2022-25 {m(2022, 2025):.2f}" + (f"; 15-yr factor x{f['f']} [{f['lo']}-{f['hi']}]" if f else ""))
    open(os.path.join(TR, "v13_recall.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "v13_recall.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
