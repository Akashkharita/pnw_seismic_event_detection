"""Budget of the post-2022 su drop: remove each known effect in turn and see how much of the drop is left.

A. The trend count (RCS + LO2 pair label, la_LO2 >= the cut, per usable pair day; drift_review.events), 2022-25
   against 2018-21, 2020-21 and 2021, cumulative steps:
     0 as is
     1 without events v13 was trained on (onset year <= 2020 in the v13 training files; C41 corrected)
     2 + without LO2's noisy 1-2 Hz days (> 5 dB; C46)
     3 + without months in which v13 at RCS agrees with v3 on v3-su detections < 0.75 (the RCS winter of 2024; C54)
B. The final label, 120 sample days (final_subset.py), su per day of all catalog events, cumulative:
     0 as is (all stations) | 1 2019 stations only (C53) | 2 + without v13 training events | 3 + without noisy LO2 days

  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/trends/su_budget.py
Out: data/trends/su_budget.txt / .json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR, factor
from drift_review import events
from decline_when import usable_days

TRAIN = "/data/wsd01/ak287/quakexnet_retrain_vel_summit"


def seen_mask(t_unix):
    o = pd.concat([pd.to_datetime(pd.read_csv(os.path.join(TRAIN, f), low_memory=False).onset, errors="coerce", utc=True).dropna()
                   for f in ["events.csv", "summit_su.csv"]])
    o = np.sort(o[o.dt.year <= 2020].astype("int64").to_numpy() / 1e9)
    return np.searchsorted(o, t_unix + 30) > np.searchsorted(o, t_unix - 90)


def ratios(r):
    m = lambda a, b: np.mean([r[y] for y in range(a, b + 1) if y in r])
    return dict(vs1821=round(m(2022, 2025) / m(2018, 2021), 3), vs2021=round(m(2022, 2025) / m(2020, 2021), 3),
                vs21=round(m(2022, 2025) / r[2021], 3) if 2021 in r else None)


def main():
    noisy = pd.read_csv(os.path.join(TR, "..", "station_qc", "lo2_noisy_days.csv")).set_index("day").above_db > 5
    vm = pd.read_csv(os.path.join(TR, "vote_months.csv"))
    bad_rcs = set(vm.month[(vm.station == "UW.RCS") & (vm.n >= 30) & (vm.su < 0.75)])
    T, out = [f"RCS months with v13/v3 su agreement < 0.75 (dropped in A3): {sorted(bad_rcs)}"], {}

    E, cut = events()
    E = E[E.year <= 2025].copy()
    E = E.merge(pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet", columns=["id", "t"]), on="id")
    E["seen"] = seen_mask(pd.to_datetime(E.t).astype("int64").to_numpy() / 1e9)
    E["noisy"] = E.day.astype(str).str[:10].map(noisy).fillna(False)
    E["month"] = E.day.astype(str).str[:7]
    days = usable_days(); days = days[days.year <= 2025]
    dd = pd.DataFrame(dict(day=days.strftime("%Y-%m-%d")))
    dd["noisy"], dd["month"], dd["year"] = dd.day.map(noisy).fillna(False), dd.day.str[:7], days.year
    steps = [("0 as is", lambda e: e, lambda d: d),
             ("1 - v13 training events", lambda e: e[~e.seen], lambda d: d),
             ("2 - noisy LO2 days", lambda e: e[~e.seen & ~e.noisy], lambda d: d[~d.noisy]),
             ("3 - bad RCS months", lambda e: e[~e.seen & ~e.noisy & ~e.month.isin(bad_rcs)], lambda d: d[~d.noisy & ~d.month.isin(bad_rcs)])]
    T.append("\nA. trend count: su per usable pair day; 2022-25 / 2018-21 | / 2020-21 | / 2021 ; 15-year factor ; yearly")
    out["A"] = {}
    for name, fe, fd in steps:
        e, d = fe(E), fd(dd)
        nd = d.groupby("year").size()
        r = {int(y): float(((e.label == "su") & (e.year == y)).sum() / nd[y]) for y in nd.index if nd[y] >= 60}
        o = ratios(r) | dict(f=factor(r), rate={y: round(v, 2) for y, v in r.items()})
        out["A"][name] = o
        T.append(f"  {name:24s} x{o['vs1821']:.2f} | x{o['vs2021']:.2f} | x{o['vs21']:.2f} ; x{o['f']['f']} [{o['f']['lo']}-{o['f']['hi']}] ; "
                 + " ".join(f"{y % 100:02d}:{v:.2f}" for y, v in r.items() if y >= 2016))

    F = pd.read_csv("/data/wsd01/ak287/trends/final_subset/feats.csv", usecols=["id", "tref", "day", "stations"] +
                    [c for c in pd.read_csv("/data/wsd01/ak287/trends/final_subset/feats.csv", nrows=1).columns if c not in ("id", "tref", "day", "stations")])
    sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
    from sklearn.ensemble import HistGradientBoostingClassifier
    from event_net import event_feats
    g = event_feats("/data/wsd01/ak287/event_net", "v13")
    cols = [c for c in g if c.startswith("q_")] + ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det",
                                                     "nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
    tr = g[g.split == "train"]; y = tr.cls.map(["eq", "px", "su"].index)
    clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=1 / y.map(y.value_counts()))
    F["label"] = np.array(["eq", "px", "su"])[clf.predict_proba(F[cols]).argmax(1)]
    F["year"] = pd.to_datetime(F.day).dt.year
    F["seen"] = seen_mask(pd.to_datetime(F.tref, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9 + 25)
    F["noisy"] = F.day.map(noisy).fillna(False)
    T.append("\nB. final label, 120 sample days: su per day of all catalog events; 2023-25 / 2019-21 ; yearly su/day")
    out["B"] = {}
    for name, f in [("0 as is (all stations)", F[F.stations == "all"]), ("1 2019 stations only", F[F.stations == "old"]),
                    ("2 + - v13 training events", F[(F.stations == "old") & ~F.seen]),
                    ("3 + - noisy LO2 days", F[(F.stations == "old") & ~F.seen & ~F.noisy])]:
        nd = f.groupby("year").day.nunique()
        r = {int(y): float(((f.label == "su") & (f.year == y)).sum() / nd[y]) for y in nd.index}
        m = lambda a, b: np.mean([r[y] for y in range(a, b + 1) if y in r])
        o = dict(ratio=round(m(2023, 2025) / m(2019, 2021), 3), rate={y: round(v, 1) for y, v in r.items()})
        out["B"][name] = o
        T.append(f"  {name:28s} x{o['ratio']:.2f} ; " + " ".join(f"{y % 100:02d}:{v:.0f}" for y, v in r.items()))
    open(os.path.join(TR, "su_budget.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "su_budget.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    main()
