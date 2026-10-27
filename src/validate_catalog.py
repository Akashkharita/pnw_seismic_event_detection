# validate_catalog.py
#
# Scores an associate_catalog.py catalog against PNSN labels, the same way data/label_rules scored the rules:
# for each PNSN event, "the" catalog event is the one with the most member peaks in [t0-30, t0+120] s
# (ties: more stations); no such event = 'none' (counts as wrong).
#   phase2 set : the 3,205 Phase 2/3 events (train 2010-17, test 2018-22), comparable to merge_energy_summary.json
#   usable set : all PNSN events usable for labels (eq <=75 km, px 20-100 km, su <=20 km), 2010-2025
# Also fits P(correct) = logistic(a + b*score) on matched 2010-17 events and reports ECE on 2018+.
#
# Usage (amploc env):
#   python validate_catalog.py --cat ../data/catalog_v2 [--base ../data/catalog_v2_nomerge]

import os
import json
import glob
import pickle
import argparse

import numpy as np
import pandas as pd

CL = ["eq", "px", "su"]
LR = "../data/label_rules"


def match(cat, P):
    m = pd.read_csv(os.path.join(cat, "members.csv.gz"), usecols=["event_id", "tp"]).sort_values("tp")
    E = pd.read_csv(os.path.join(cat, "events.csv"), usecols=["event_id", "label", "n_sta", "score"]).set_index("event_id")
    tp, eid = m.tp.values, m.event_id.values
    lab, sc = [], []
    for t0 in P.t.astype("int64").values / 1e9:
        i, j = np.searchsorted(tp, t0 - 30), np.searchsorted(tp, t0 + 120, side="right")
        if j == i:
            lab.append("none"); sc.append(np.nan); continue
        c = pd.Series(eid[i:j]).value_counts()
        best = c[c == c.max()].index
        b = E.loc[best].n_sta.idxmax()
        lab.append(E.at[b, "label"]); sc.append(E.at[b, "score"])
    return np.array(lab, object), np.array(sc)


def f1(y, p):
    return float(np.mean([2 * ((p == c) & (y == c)).sum() / max((p == c).sum() + (y == c).sum(), 1) for c in CL]))


def report(name, y, p, idx, rng, base=None):
    yy, pp = y[idx], p[idx]
    det = pp != "none"
    r = dict(n=int(len(idx)), f1=f1(yy, pp), f1_detected=f1(yy[det], pp[det]), acc=float((yy == pp).mean()), none=float((pp == "none").mean()),
             recall={c: float(((pp == c) & (yy == c)).sum() / max((yy == c).sum(), 1)) for c in CL},
             px_su=float(((yy == "px") & (pp == "su")).sum() / max((yy == "px").sum(), 1)),
             eq_su=float(((yy == "eq") & (pp == "su")).sum() / max((yy == "eq").sum(), 1)))
    if base is not None:
        dd = []
        for _ in range(1000):
            i = rng.choice(len(yy), len(yy)); dd.append(f1(yy[i], pp[i]) - f1(yy[i], base[idx][i]))
        r["dF1_vs_base_ci"] = [float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))]
    print(f"{name:22s} n={r['n']:6d} F1 {r['f1']:.4f} (detected {r['f1_detected']:.4f}) acc {r['acc']:.3f} none {r['none']:.3f} "
          f"px>su {r['px_su']:.3f} eq>su {r['eq_su']:.3f}" + (f" dF1 CI {np.round(r['dF1_vs_base_ci'], 4)}" if base is not None else ""),
          flush=True)
    return r


def calibrate(y, p, s, fit, test):
    ok = (p != "none") & ~np.isnan(s); c = (y == p).astype(float)
    a, b = 0.0, 1.0
    X, Y = s[fit & ok], c[fit & ok]
    for _ in range(50):                                   # Newton steps for 2-parameter logistic regression
        z = 1 / (1 + np.exp(-(a + b * X))); g = np.array([(Y - z).sum(), ((Y - z) * X).sum()])
        h = np.array([[(z * (1 - z)).sum(), (z * (1 - z) * X).sum()], [(z * (1 - z) * X).sum(), (z * (1 - z) * X * X).sum()]])
        a, b = np.array([a, b]) + np.linalg.solve(h, g)
    pt = 1 / (1 + np.exp(-(a + b * s[test & ok]))); ct = c[test & ok]
    bins = np.clip((pt * 10).astype(int), 0, 9)
    ece = float(sum(abs(pt[bins == k].mean() - ct[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any()))
    print(f"calibration: P(correct) = logistic({a:.3f} + {b:.3f}*score), test ECE {ece:.3f}", flush=True)
    return dict(a=float(a), b=float(b), test_ece=ece)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="../data/catalog_v2")
    ap.add_argument("--base", default=None, help="another catalog to compare with (paired bootstrap of dF1)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)

    P = pd.read_pickle(os.path.join(LR, "pnsn_labels.pkl"))
    lids = {pickle.load(open(f, "rb"))["lid"] for f in glob.glob(os.path.join(LR, "phase2/ev/*.pkl"))}
    P["phase2"] = P.lid.isin(lids)
    use = ((P.etype == "eq") & (P.dist <= 75)) | ((P.etype == "px") & (P.dist >= 20) & (P.dist <= 100)) | \
          ((P.etype == "su") & (P.dist <= 20))
    P = P[use | P.phase2].reset_index(drop=True)
    y = P.etype.values; yr = P.t.dt.year.values
    p, s = match(args.cat, P)
    b = match(args.base, P)[0] if args.base else None

    out = {}
    ph = P.phase2.values
    out["phase2_train"] = report("phase2 train 2010-17", y, p, np.where(ph & (yr <= 2017))[0], rng, b)
    out["phase2_test"] = report("phase2 test 2018-22", y, p, np.where(ph & (yr >= 2018))[0], rng, b)
    us = (((P.etype == "eq") & (P.dist <= 75)) | ((P.etype == "px") & (P.dist >= 20) & (P.dist <= 100)) |
          ((P.etype == "su") & (P.dist <= 20))).values
    out["usable_2010_17"] = report("usable 2010-17", y, p, np.where(us & (yr <= 2017))[0], rng, b)
    out["usable_2018_25"] = report("usable 2018-25", y, p, np.where(us & (yr >= 2018))[0], rng, b)
    out["calibration"] = calibrate(y, p, s, us & (yr <= 2017), us & (yr >= 2018))
    T = pd.crosstab(pd.Series(y[us & (yr >= 2018)], name="pnsn"), pd.Series(p[us & (yr >= 2018)], name="catalog"))
    print(T.to_string(), flush=True)
    out["confusion_usable_2018_25"] = T.to_dict()
    json.dump(out, open(os.path.join(args.cat, "validation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
