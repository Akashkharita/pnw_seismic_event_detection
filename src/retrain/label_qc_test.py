"""Before adding label-only station QC: how many final labels change if a degraded station is left out of the event
features? Two cases found in the trend work:
  hum:  UW.LO2 on days with 1-2 Hz noise (data/station_qc/lo2_noisy_days.csv, > 5 dB), where v13 at LO2 calls su px
        (C44, C46); NOISY_N random such days (seed 0).
  rcs:  UW.RCS in 2024-11 .. 2025-01, where v13 at RCS agrees with v3 on su only ~0.63 (C54); every day.
Controls, to tell a fault from the plain cost of losing a station: hum_ctrl, UW.LO2 left out on NOISY_N quiet LO2
days of the same years (<= 1 dB); rcs_ctrl, UW.RCS left out in 2023-11 .. 2024-01 (same season, v13 normal).
Per day the features (event_net.event_feats) are computed as is and with that station's rows dropped, and labelled
with the deployed event model (live/model.pkl). Reported: label changes, su / px / eq shares, and the same for the
events in which the station was one of the detecting stations.

  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/label_qc_test.py
Out: data/station_qc/label_qc_test.txt; /data/wsd01/ak287/relabel/label_qc_test/feats.csv
"""
import os, sys, shutil, tempfile
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
RELABEL = "/data/wsd01/ak287/relabel/days"
OUT = "/data/wsd01/ak287/relabel/label_qc_test"
QC = os.path.join(HERE, "..", "..", "data", "station_qc")
NOISY_N = 80
CL = ["eq", "px", "su"]


def feats(job):
    from event_net import event_feats
    case, sta, day = job
    drop = {sta} if isinstance(sta, str) else set(sta)
    d = os.path.join(RELABEL, day)
    q = os.path.join(d, "qxn.csv")
    if not os.path.exists(os.path.join(d, "DONE")) or not os.path.exists(q) or os.path.getsize(q) < 50:
        return None
    q = pd.read_csv(os.path.join(d, "qxn.csv"))
    had = set(q.id[q.station.isin(drop) & (q.model == "v13") & ((1 - q.p_no) >= 0.5) & (q.snr_db >= 6)])
    full = event_feats(d, "v13").assign(run="as is")
    tmp = tempfile.mkdtemp(dir=OUT)
    try:
        shutil.copy(os.path.join(d, "events.csv"), tmp)
        q[~q.station.isin(drop)].to_csv(os.path.join(tmp, "qxn.csv"), index=False)
        pk = pd.read_csv(os.path.join(d, "picks.csv"))
        pk[~pk.station.isin(drop)].to_csv(os.path.join(tmp, "picks.csv"), index=False)
        drop = event_feats(tmp, "v13").assign(run="without")
    finally:
        shutil.rmtree(tmp)
    return pd.concat([full, drop]).assign(day=day, case=case, station=sta if isinstance(sta, str) else "+".join(sorted(drop)), had=lambda x: x.id.isin(had))


def main():
    os.makedirs(OUT, exist_ok=True)
    n = pd.read_csv(os.path.join(QC, "lo2_noisy_days.csv"))
    n = n[n.day <= "2025-12-31"]
    rng = np.random.default_rng(0)
    noisy = rng.choice(n.day[n.above_db > 5].to_numpy(), NOISY_N, replace=False)
    yrs = pd.Series(noisy).str[:4].value_counts()                       # quiet days drawn with the same years
    quiet = np.concatenate([rng.choice(n.day[(n.above_db <= 1) & (n.day.str[:4] == y)].to_numpy(), k, replace=False) for y, k in yrs.items()])
    cases = {"hum": [("UW.LO2", d) for d in noisy], "hum_ctrl": [("UW.LO2", d) for d in quiet],
             "rcs": [("UW.RCS", d) for d in pd.date_range("2024-11-01", "2025-01-31").strftime("%Y-%m-%d")],
             "rcs_ctrl": [("UW.RCS", d) for d in pd.date_range("2023-11-01", "2024-01-31").strftime("%Y-%m-%d")]}
    parts = []
    for case, jobs in cases.items():
        f = os.path.join(OUT, f"feats_{case}.csv")
        if not os.path.exists(f):
            with Pool(12) as p:
                pd.concat([x for x in p.imap_unordered(feats, [(case, s, d) for s, d in jobs]) if x is not None], ignore_index=True).to_csv(f, index=False)
        parts.append(pd.read_csv(f))
    F = pd.concat(parts, ignore_index=True)
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    sys.path.insert(0, os.path.join(HERE, "..", "..", "dashboard", "live"))
    from update import COLS
    F["label"] = np.array(CL)[clf.predict_proba(F[COLS]).argmax(1)]
    T = []
    for case, x in F.groupby("case"):
        W = x.pivot_table(index="id", columns="run", values="label", aggfunc="first").dropna()
        W = W.join(x[x.run == "as is"].set_index("id")[["had"]])
        T.append(f"{case}: station {x.station.iloc[0]} left out, {x.day.nunique()} days, {len(W)} events "
                 f"({int(W.had.sum())} with that station detecting)")
        for name, w in [("all events", W), ("station detecting", W[W.had])]:
            a, b = w["as is"].value_counts(normalize=True).reindex(CL, fill_value=0), w["without"].value_counts(normalize=True).reindex(CL, fill_value=0)
            ch = (w["as is"] != w["without"])
            T.append(f"  {name:18s} changed {ch.mean():.1%} ({int(ch.sum())})   as is " + " ".join(f"{c} {a[c]:.3f}" for c in CL)
                     + "  ->  without " + " ".join(f"{c} {b[c]:.3f}" for c in CL))
            T.append("     " + ", ".join(f"{p}->{q} {k}" for (p, q), k in w[ch].groupby(["as is", "without"]).size().items()))
    open(os.path.join(QC, "label_qc_test.txt"), "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
