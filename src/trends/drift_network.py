"""Did the RCS + LO2 labels drift in 2022? The same counted pair events (drift_review.events) labelled three ways:
  pair:    sum_prob over the RCS and LO2 v13 rows (what the trend counts),
  others:  sum_prob over the v13 rows of every other station (independent of RCS and LO2),
  final:   the final catalog label (all stations, data/.../final/labels.pkl).
If the pair's su share drops in 2022-25 and the others' does not, the drop is RCS/LO2 drift; if both drop, it is on
the mountain (or network-wide). Also the agreement of pair with others per era, and the su rate per day by method.

  ~/miniconda3/envs/surface/bin/python src/trends/drift_network.py
Out: data/trends/drift_network.txt / .json
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from old_labels import sum_prob
from pair_trend import PAIR, RELABEL
from drift_review import events

IDS = None


def one(d):
    f = os.path.join(d, "qxn.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 50:
        return None
    q = pd.read_csv(f, usecols=["id", "station", "model", "snr_db", "p_eq", "p_px", "p_su"])
    return q[(q.model == "v13") & ~q.station.isin(PAIR) & q.id.isin(IDS)].drop(columns="model")


def init(ids):
    global IDS
    IDS = ids


def main():
    E, cut = events()
    days = sorted({os.path.join(RELABEL, d) for d in E.day.astype(str)})
    with Pool(16, initializer=init, initargs=(set(E.id),)) as p:
        O = pd.concat([x for x in p.imap(one, days, chunksize=10) if x is not None], ignore_index=True)
    L = sum_prob(O); L.index.name = "id"
    E = E.merge(L[["label", "n_sta"]].rename(columns={"label": "others", "n_sta": "n_others"}).reset_index(), on="id", how="left")
    F = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "label"]].rename(columns={"label": "final"})
    E = E.merge(F, on="id", how="left").rename(columns={"label": "pair"})
    E["era2"] = np.select([E.year <= 2017, E.year <= 2021], ["2010-17", "2018-21"], "2022-25")
    T, out = [f"counted pair events {len(E)}; with other-station rows {E.others.notna().mean():.3f}; median other stations {E.n_others.median()}"], {}
    T.append("\nsu share of counted events, per year: pair | others | final")
    rows = {}
    for y, g in E.groupby("year"):
        rows[int(y)] = {m: round(float((g[m] == "su").mean()), 3) for m in ["pair", "others", "final"]}
        T.append(f"  {y}: {rows[y]['pair']:.2f} | {rows[y]['others']:.2f} | {rows[y]['final']:.2f}   n={len(g)}, other stations {g.n_others.median():.0f}")
    out["share"] = rows
    T.append("\nper era: share su by pair / others / final; agreement of pair with others; of others-su, share the pair calls su (pair recall vs others)")
    for era, g in E.groupby("era2"):
        h = g[g.others.notna()]
        o = dict(n=len(g), pair=round(float((g.pair == "su").mean()), 3), others=round(float((g.others == "su").mean()), 3),
                 final=round(float((g.final == "su").mean()), 3), agree=round(float((h.pair == h.others).mean()), 3),
                 pair_recall_vs_others=round(float((h.pair[h.others == "su"] == "su").mean()), 3),
                 pair_prec_vs_others=round(float((h.others[h.pair == "su"] == "su").mean()), 3),
                 others_su_called_px=round(float((h.pair[h.others == "su"] == "px").mean()), 3),
                 others_su_called_eq=round(float((h.pair[h.others == "su"] == "eq").mean()), 3))
        out[era] = o
        T.append(f"  {era}: n={o['n']} su share pair {o['pair']} others {o['others']} final {o['final']} | agree {o['agree']} | "
                 f"pair recall {o['pair_recall_vs_others']} (others-su called px {o['others_su_called_px']}, eq {o['others_su_called_eq']}) | pair precision {o['pair_prec_vs_others']}")
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["ns"] = sd.net + "." + sd.sta
    u = sd[sd.usable & sd.ns.isin(PAIR)].groupby("day").ns.nunique()
    nd = pd.Series(1, index=pd.DatetimeIndex(u[u == 2].index)).groupby(lambda d: d.year).sum()
    T.append("\nsu per day among counted events by labelling method, 15-year factor [90% range] | without 2025")
    out["factor"] = {}
    for m in ["pair", "others", "final"]:
        r = {int(y): round(float((g[m] == "su").sum() / nd[y]), 3) for y, g in E.groupby("year") if nd.get(y, 0) >= 60}
        f, f2 = factor(r), factor({y: v for y, v in r.items() if y < 2025})
        out["factor"][m] = dict(rate=r, f=f, no2025=f2)
        T.append(f"  {m:6s} x{f['f']} [{f['lo']}-{f['hi']}] | x{f2['f']} [{f2['lo']}-{f2['hi']}]   " + " ".join(f"{y % 100:02d}:{v}" for y, v in r.items()))
    open(os.path.join(TR, "drift_network.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "drift_network.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
