"""p_deep: how much a summit su looks like a PNSN earthquake below sea level. A ranking score for review, not a label.

summit_depth.py: our own 3-D grid-search locations (volpick P/S picks) give a depth and a pick misfit (eq ~0.13 s,
su ~1.1 s). A binary model on the consistent PNSN matches within 10 km of the summit, 2010-2022:
PNSN eq with PNSN depth >= 0 km (below sea level, every prediction of the deployed model) (1) against PNSN su (0);
the deployed 21 features + summit_pick_diag picker probabilities + summit_depth location (z, misfit, z range, pick
counts). Leave-years-out on the events the deployed model calls su (48 deep eq, 1472 su): AUC 0.91, 65% of the deep
eq caught at 2% of su flagged, 73% at 5%. The PNSN eq above sea level are left out of the fit: they look like su
(summit_eq_review) and are scored by lf_score.py.

fit:    model + out-of-fold scores of the PNSN su the deployed model calls su (the reference for deep_pct)
score:  every catalog su (live labels) with top_d_summit <= TOPD (as lf_score.py), per relabel day:
          p_deep    model probability (class-balanced)
          deep_pct  share of the reference PNSN su scoring below it; >= 0.98 is the 2% cut above
          z, misfit our grid-search depth (km below sea level) and pick misfit (s)
        deep_all.csv keeps p_deep / deep_pct only for located events (>= 4 P picks) with >= MIN_SNR10 stations >= 10 dB.
        First full run (2010 - Nov 2024, 625k summit su): weak su score high for being small (median deep_pct 0.97-0.99
        at <= 7 stations), unlocated ones for the missing location (42% >= 0.98 at >= 8), and even located >= 8 su
        have median 0.69 with 8.6% >= 0.98 against 2% for PNSN su: catalog su are not PNSN su, so a ranking only

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/deep_score.py fit
    OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/retrain/deep_score.py score --procs 16
Out: /data/wsd01/ak287/deep/model.pkl, days/<day>.csv, deep_all.csv
"""
import os, sys, argparse
from multiprocessing import get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strength_diag import EN, RELABEL, MATCH, CL, Q, AMP, PICK   # noqa: E402
from summit_pick_diag import NEW, extra                           # noqa: E402
from summit_depth import day_depths                               # noqa: E402

OUT = "/data/wsd01/ak287/deep"
LABELS = "/data/wsd01/ak287/live/labels"
LOC = ["z", "misfit", "z_lo", "z_hi", "locP", "locS"]
COLS = Q + AMP + PICK + NEW + LOC
MIN_SNR10 = 8


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier
    C = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))["C"].reset_index(drop=True)
    P = pd.read_csv(MATCH)[["evid", "t"]].drop_duplicates("evid").set_index("evid")
    t0 = pd.to_datetime(C.evid.map(P.t), utc=True, format="ISO8601")
    dt = (pd.to_datetime(C.tref, utc=True, format="ISO8601") - t0).dt.total_seconds()
    tp = np.where(C.etype == "su", 0, np.hypot(C.dist.fillna(0), 8) / 6.0)
    C = C[(dt >= tp - 8) & (dt <= tp + 12) & (C.dist <= 10) & C.etype.isin(["eq", "su"])]
    D = pd.read_csv(os.path.join(HERE, "..", "..", "data", "label_rules", "pnsn_eq_100km.csv"))[["id", "depth"]]
    C = C.assign(pnsn_depth=C.evid.map(D.set_index("id").depth))
    C = C[(C.etype == "su") | (C.pnsn_depth >= 0)]
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    C = C.assign(pred=np.array(CL)[clf.predict(C[Q + AMP + PICK])])
    C = C.merge(pd.read_pickle(os.path.join(EN, "summit_pick_extra.pkl")), on="id", how="left")
    C = C.merge(pd.read_pickle(os.path.join(EN, "summit_depth.pkl")), on="id", how="left").reset_index(drop=True)
    y = (C.etype == "eq").to_numpy().astype(int)
    bal = lambda yy: 1 / pd.Series(yy).map(pd.Series(yy).value_counts()).to_numpy()
    new = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4, random_state=0)
    m = new().fit(C[COLS], y, sample_weight=bal(y))
    fold = C.year.map({yr: i % 5 for i, yr in enumerate(sorted(C.year.unique()))}).to_numpy()
    oof = np.zeros(len(C))
    for k in range(5):
        t = fold != k
        oof[~t] = new().fit(C[COLS][t], y[t], sample_weight=bal(y[t])).predict_proba(C[COLS][~t])[:, 1]
    ref = np.sort(oof[(y == 0) & (C.pred == "su").to_numpy()])
    S = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))["C"]
    topd = float(pd.read_pickle(os.path.join("/data/wsd01/ak287/lf", "model.pkl"))["topd"])
    os.makedirs(os.path.join(OUT, "days"), exist_ok=True)
    pd.to_pickle(dict(model=m, ref=ref, topd=topd), os.path.join(OUT, "model.pkl"))
    hard = (C.pred == "su").to_numpy() & (y == 1)
    print(f"fit on deep eq {y.sum()} / su {(1 - y).sum()}; TOPD {topd:.2f}; ref su {len(ref)}, 98th pct {np.quantile(ref, 0.98):.3f}; "
          f"deep eq the model calls su caught at 98th pct (out of fold): {np.mean(oof[hard] >= np.quantile(ref, 0.98)):.2f}")


_M = {}


def score_day(day):
    from event_net import event_feats
    f = os.path.join(OUT, "days", day + ".csv")
    if os.path.exists(f):
        return day, -1
    if "m" not in _M:
        _M.update(pd.read_pickle(os.path.join(OUT, "model.pkl")))
    cols = ["id", "tref", "top_d_summit", "n_snr10", "p_su", "z", "misfit", "p_deep", "deep_pct"]
    lf = os.path.join(LABELS, day + ".csv")
    lab = pd.read_csv(lf) if os.path.getsize(lf) > 2 else pd.DataFrame()
    if not len(lab) or not len(lab := lab[(lab.label == "su") & (lab.top_d_summit <= _M["topd"])]):
        pd.DataFrame(columns=cols).to_csv(f + ".part", index=False); os.replace(f + ".part", f)
        return day, 0
    keep = set(lab.id)
    e = event_feats(os.path.join(RELABEL, day), "v13")
    e = e[e.id.isin(keep)].merge(extra((day, keep)), on="id", how="left").merge(day_depths((day, keep)), on="id", how="left")
    for c in LOC:
        if c not in e:
            e[c] = np.nan
    p = _M["model"].predict_proba(e[COLS])[:, 1]
    e = e.assign(p_deep=p.round(4), deep_pct=(np.searchsorted(_M["ref"], p) / len(_M["ref"])).round(3)).merge(lab[["id", "p_su"]], on="id")
    e[cols].to_csv(f + ".part", index=False); os.replace(f + ".part", f)
    return day, len(e)


def score(procs):
    days = sorted(x[:-4] for x in os.listdir(LABELS) if x.endswith(".csv")
                  and os.path.exists(os.path.join(RELABEL, x[:-4], "DONE")))
    with get_context("spawn").Pool(procs) as p:
        for i, (d, n) in enumerate(p.imap_unordered(score_day, days, chunksize=1)):
            if i % 100 == 0:
                print(i, len(days), d, n, flush=True)
    A = pd.concat([pd.read_csv(os.path.join(OUT, "days", d + ".csv")) for d in days
                   if os.path.getsize(os.path.join(OUT, "days", d + ".csv")) > 80])
    A.loc[(A.n_snr10 < MIN_SNR10) | A.z.isna(), ["p_deep", "deep_pct"]] = np.nan
    A.to_csv(os.path.join(OUT, "deep_all.csv"), index=False)
    b = pd.cut(A.n_snr10, [-1, 3, 7, 999], labels=["<=3", "4-7", ">=8"])
    print(f"{len(A)} summit su scored; deep_pct >= 0.98 by strength:\n" + A.groupby(b, observed=True).agg(
        n=("deep_pct", "size"), med=("deep_pct", "median"), f98=("deep_pct", lambda v: (v >= 0.98).sum()),
        misfit=("misfit", "median"), z=("z", "median")).round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["fit", "score"]); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    fit() if a.stage == "fit" else score(a.procs)
