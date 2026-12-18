"""Do the six CC stations added within 22 km in 2020-21 (CRBN, GTWY, KAUT, OPCH, PARA, VOIT) make the final event label
better or worse? With them, the 2023-25 su share is ~5 points lower than without them (C53), and the event model was
trained on events before 2021, when they hardly ran. Scored against PNSN analyst labels of 2021-25 (never trained on):
PNSN su and eq within 20 km of the summit, matched to catalog events (validate/matches_pnsn.csv). Every day with such an
event: features as is and without the six (label_qc_test.feats), labelled with the deployed model (live/model.pkl).

  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/station_set_test.py
Out: data/station_qc/station_set_test.txt; /data/wsd01/ak287/relabel/label_qc_test/feats_newsta.csv
"""
import os, sys
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from label_qc_test import feats, OUT, QC, CL

NEW = ("CC.CRBN", "CC.GTWY", "CC.KAUT", "CC.OPCH", "CC.PARA", "CC.VOIT")
R_KM = 20.0


def pnsn():
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    p = p[p.cat_id.notna() & p.year.between(2021, 2025) & p.etype.isin(["eq", "su"]) & (p.dist <= R_KM)]
    p["d"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    return p.rename(columns={"cat_id": "id"})[["id", "d", "etype", "year"]]


def main():
    P = pnsn()
    f = os.path.join(OUT, "feats_newsta.csv")
    if not os.path.exists(f):
        with Pool(12) as p:
            pd.concat([x for x in p.imap_unordered(feats, [("newsta", NEW, d) for d in sorted(P.d.unique())]) if x is not None],
                      ignore_index=True).to_csv(f, index=False)
    F = pd.read_csv(f)
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    sys.path.insert(0, os.path.join(HERE, "..", "..", "dashboard", "live"))
    from update import COLS
    F["label"] = np.array(CL)[clf.predict_proba(F[COLS]).argmax(1)]
    W = F.pivot_table(index="id", columns="run", values="label", aggfunc="first").dropna()
    W = W.join(F[F.run == "as is"].set_index("id")[["had", "day"]])
    T = [f"days {F.day.nunique()}, events {len(W)} ({int(W.had.sum())} with a new station detecting)",
         "all events of these days: share as is -> without the six"]
    for name, w in [("all", W), ("new station detecting", W[W.had])]:
        a, b = w["as is"].value_counts(normalize=True).reindex(CL, fill_value=0), w["without"].value_counts(normalize=True).reindex(CL, fill_value=0)
        T.append(f"  {name:22s} " + " ".join(f"{c} {a[c]:.3f}" for c in CL) + "  ->  " + " ".join(f"{c} {b[c]:.3f}" for c in CL)
                 + f"   changed {(w['as is'] != w['without']).mean():.1%}")
    X = P.merge(W.reset_index(), on="id")
    T.append(f"\nagainst PNSN analyst labels (<= {R_KM:.0f} km, 2021-25): recall as is | without the six   (n)")
    for et, x in X.groupby("etype"):
        for name, h in [("all", x), ("new station detecting", x[x.had])]:
            T.append(f"  PNSN {et} {name:22s} {(h['as is'] == et).mean():.3f} | {(h['without'] == et).mean():.3f}   (n={len(h)})")
    T.append("  by year, PNSN su | PNSN eq (as is | without)")
    for y, x in X.groupby("year"):
        r = lambda e: f"{(x[x.etype == e]['as is'] == e).mean():.2f} | {(x[x.etype == e]['without'] == e).mean():.2f} (n={int((x.etype == e).sum())})"
        T.append(f"    {y}: su {r('su')}   eq {r('eq')}")
    ch = X[X["as is"] != X["without"]]
    T.append(f"\nPNSN events whose label changes: {len(ch)}; right as is {(ch['as is'] == ch.etype).sum()}, right without {(ch['without'] == ch.etype).sum()}")
    open(os.path.join(QC, "station_set_test.txt"), "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
