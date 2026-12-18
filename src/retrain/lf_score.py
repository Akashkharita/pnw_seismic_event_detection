"""p_lf: how much a summit su looks like the PNSN summit earthquakes the deployed model calls su (lf_flag.py).
A ranking score for review, not a label.

fit:    the F21+pk model of lf_flag.py (deployed 21 features + summit_pick_diag picker probabilities), PNSN eq (1)
        against PNSN su (0) among the consistent PNSN matches within 10 km of the summit that the deployed model calls
        su, 2010-2022, every year; class-balanced. Saves the model and the scores of the PNSN su it was fit on.
score:  every catalog event labelled su (live labels) with top_d_summit <= TOPD (the amplitude-weighted distance
        of the loudest stations from the summit; TOPD covers 95% of the fit events), per relabel day:
          p_lf     model probability (class-balanced, so 0.5 is not "even odds")
          lf_pct   share of the fit PNSN su scoring below it; lf_pct >= 0.95 is the 5% false-flag cut of lf_flag.py,
                   where ~44% of the PNSN summit eq the model calls su are caught (leave-years-out)
        lf_all.csv keeps both only for events with >= MIN_SNR10 stations >= 10 dB: the fit events are strong (PNSN su
        median 10), and weaker catalog su score high for being small (median lf_pct ~0.83 at <= 7 against 0.46 at >= 8)

    OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/retrain/lf_score.py fit
    OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/retrain/lf_score.py score --procs 12
Out: /data/wsd01/ak287/lf/model.pkl, days/<day>.csv (id, tref, top_d_summit, n_snr10, p_su, p_lf, lf_pct), lf_all.csv
"""
import os, sys, argparse
from multiprocessing import get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strength_diag import EN, RELABEL, MATCH, CL, Q, AMP, PICK   # noqa: E402
from summit_pick_diag import NEW, extra                           # noqa: E402

OUT = "/data/wsd01/ak287/lf"
LABELS = "/data/wsd01/ak287/live/labels"
COLS = Q + AMP + PICK + NEW
MIN_SNR10 = 8


def fit():
    from sklearn.ensemble import HistGradientBoostingClassifier
    C = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))["C"].reset_index(drop=True)
    P = pd.read_csv(MATCH)[["evid", "t"]].drop_duplicates("evid").set_index("evid")
    t0 = pd.to_datetime(C.evid.map(P.t), utc=True, format="ISO8601")
    dt = (pd.to_datetime(C.tref, utc=True, format="ISO8601") - t0).dt.total_seconds()
    tp = np.where(C.etype == "su", 0, np.hypot(C.dist.fillna(0), 8) / 6.0)
    C = C[(dt >= tp - 8) & (dt <= tp + 12) & (C.dist <= 10) & C.etype.isin(["eq", "su"])]
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    C = C[np.array(CL)[clf.predict(C[Q + AMP + PICK])] == "su"]
    C = C.merge(pd.read_pickle(os.path.join(EN, "summit_pick_extra.pkl")), on="id")
    y = (C.etype == "eq").to_numpy().astype(int)
    w = 1 / pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
    new = lambda: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4, random_state=0)
    m = new().fit(C[COLS], y, sample_weight=w)
    fold = C.year.map({yr: i % 5 for i, yr in enumerate(sorted(C.year.unique()))}).to_numpy()
    oof = np.zeros(len(C))                                    # reference scores out of fold, as lf_flag.py: in-sample
    for k in range(5):                                        # PNSN su score low and every catalog su looks high
        t = fold != k
        oof[~t] = new().fit(C[COLS][t], y[t], sample_weight=w[t]).predict_proba(C[COLS][~t])[:, 1]
    ref = np.sort(oof[y == 0])
    topd = float(np.quantile(C.top_d_summit, 0.95))
    os.makedirs(os.path.join(OUT, "days"), exist_ok=True)
    pd.to_pickle(dict(model=m, ref=ref, topd=topd), os.path.join(OUT, "model.pkl"))
    print(f"fit on eq {y.sum()} / su {(1 - y).sum()}; TOPD {topd:.2f} km; PNSN su p_lf 95th pct {np.quantile(ref, 0.95):.3f}")


_M = {}


def score_day(day):
    from event_net import event_feats
    f = os.path.join(OUT, "days", day + ".csv")
    if os.path.exists(f):
        return day, -1
    if "m" not in _M:
        _M.update(pd.read_pickle(os.path.join(OUT, "model.pkl")))
    lab = pd.read_csv(os.path.join(LABELS, day + ".csv")) if os.path.getsize(os.path.join(LABELS, day + ".csv")) > 2 else pd.DataFrame()
    cols = ["id", "tref", "top_d_summit", "n_snr10", "p_su", "p_lf", "lf_pct"]
    if not len(lab) or not len(lab := lab[(lab.label == "su") & (lab.top_d_summit <= _M["topd"])]):
        pd.DataFrame(columns=cols).to_csv(f + ".part", index=False); os.replace(f + ".part", f)
        return day, 0
    e = event_feats(os.path.join(RELABEL, day), "v13")
    e = e[e.id.isin(lab.id)].merge(extra((day, set(lab.id))), on="id", how="left")
    p = _M["model"].predict_proba(e[COLS])[:, 1]
    e = e.assign(p_lf=p.round(4), lf_pct=(np.searchsorted(_M["ref"], p) / len(_M["ref"])).round(3)).merge(lab[["id", "p_su"]], on="id")
    e[cols].to_csv(f + ".part", index=False); os.replace(f + ".part", f)
    return day, len(e)


def score(procs):
    days = sorted(x[:-4] for x in os.listdir(LABELS) if x.endswith(".csv")
                  and os.path.exists(os.path.join(RELABEL, x[:-4], "DONE")))
    with get_context("spawn").Pool(procs) as p:
        for i, (d, n) in enumerate(p.imap_unordered(score_day, days, chunksize=2)):
            if i % 200 == 0:
                print(i, len(days), d, n, flush=True)
    A = pd.concat([pd.read_csv(os.path.join(OUT, "days", d + ".csv")) for d in days
                   if os.path.getsize(os.path.join(OUT, "days", d + ".csv")) > 60])
    A.loc[A.n_snr10 < MIN_SNR10, ["p_lf", "lf_pct"]] = np.nan
    A.to_csv(os.path.join(OUT, "lf_all.csv"), index=False)
    print(f"{len(A)} summit su, {A.lf_pct.notna().sum()} scored (>= {MIN_SNR10} stations); lf_pct >= 0.95: {(A.lf_pct >= 0.95).sum()} ({(A.lf_pct >= 0.95).mean():.1%}); "
          f">= 0.99: {(A.lf_pct >= 0.99).sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("stage", choices=["fit", "score"]); ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    fit() if a.stage == "fit" else score(a.procs)
