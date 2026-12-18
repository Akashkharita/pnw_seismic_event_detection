"""Does training-set coverage fix the event model's weak eq/px -> su errors? Diagnostic, not a deployment.

strength_diag.py ruled out a strength shortcut: without the strength features, or with every class's strength mix
equalised, weak PNSN earthquakes still go to su about half the time. The errors are mostly distant (40-75 km) events
that are weak at the Rainier stations, and the training earthquakes and blasts were selected by an analyst pick at a
Rainier station, so weak distant events were never in training: the only weak events the model saw were the curated
summit su. Here the PNSN events matched to catalog events on relabel days (strength_diag_feats.pkl: features from the
relabel run, as deployed; events that trained the deployed model left out) are added to training, up to 2020:
  W0 deployed        event_net training events only
  W1 + eq/px         plus the matched PNSN eq and px of 2010-2020, every strength
  W2 + eq/px/su      plus the matched PNSN su of 2010-2020 as well
Matches are kept only when the catalog onset falls within -8 .. +12 s of the PNSN origin plus the P travel time
(8 km depth, 6 km/s; su: the origin): 51% of random 150 s windows hold a catalog event, so most weak distant matches
in the -30 .. +120 s window are other events (CONSISTENT=0 keeps them all, the first run).
Same 21 features, class-balanced weights, 300 iterations. Scored on the matched PNSN events of 2021-2022 (C test),
Test A, Test B and 300 random catalog days (K), each by strength (stations >= 10 dB).

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/coverage_diag.py
Out: /data/wsd01/ak287/event_net/coverage_diag.txt
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strength_diag import EN, SUMMIT, CL, Q, AMP, PICK, SNRB, BIN    # noqa: E402

COLS = Q + AMP + PICK
TEST_FROM = 2021
CONSISTENT = os.environ.get("CONSISTENT", "1") == "1"   # see the docstring
MATCH = "/data/wsd01/ak287/live/pnsn_match.csv"


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score
    from event_net import event_feats
    f = event_feats(EN, "v13")
    sm = event_feats(SUMMIT, "v13")
    tr0 = f[f.split == "train"].assign(add="event_net")
    A = f[(f.split == "test") & (f.source == "pnsn")]
    X = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))
    C, K = X["C"].reset_index(drop=True), X["K"].reset_index(drop=True)
    C = C.assign(cls=C.etype)
    if CONSISTENT:                                   # only matches whose onset fits the PNSN origin + P travel time
        P = pd.read_csv(MATCH)[["evid", "t"]]
        t0 = pd.to_datetime(C.evid.map(P.set_index("evid").t), utc=True, format="ISO8601")
        dt = (pd.to_datetime(C.tref, utc=True, format="ISO8601") - t0).dt.total_seconds()
        tp = np.where(C.etype == "su", 0, np.hypot(C.dist.fillna(0), 8) / 6.0)
        C = C[(dt >= tp - 8) & (dt <= tp + 12)]
    Ctr, Cte = C[C.year < TEST_FROM], C[C.year >= TEST_FROM]
    V = {"W0 deployed": tr0,
         "W1 + eq/px": pd.concat([tr0, Ctr[Ctr.cls != "su"].assign(add="matched")], ignore_index=True),
         "W2 + eq/px/su": pd.concat([tr0, Ctr.assign(add="matched")], ignore_index=True)}
    L = [f"C train years (< {TEST_FROM}) by strength:\n" + pd.crosstab(Ctr.cls, BIN(Ctr.n_snr10)).to_string(),
         f"C test ({TEST_FROM}-22) by strength:\n" + pd.crosstab(Cte.cls, BIN(Cte.n_snr10)).to_string(), ""]
    rnd = sm.in_random.to_numpy().astype(bool)
    for name, tr in V.items():
        y = tr.cls.map(CL.index).to_numpy()
        w = 1 / pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[COLS], y, sample_weight=w)
        L.append(f"=== {name}: train {tr.groupby(['add', 'cls']).size().to_dict()}")
        yc = Cte.cls.map(CL.index).to_numpy(); pc = clf.predict(Cte[COLS])
        T = pd.crosstab([Cte.cls, BIN(Cte.n_snr10).rename("n10")], pd.Series(np.array(CL)[pc], index=Cte.index, name="pred"),
                        normalize="index").round(3)
        T["n"] = Cte.groupby([Cte.cls, BIN(Cte.n_snr10)], observed=True).size()
        L.append(f"C test macro F1 {f1_score(yc, pc, average='macro'):.3f}; by strength: " +
                 ", ".join(f"{b} {f1_score(yc[k], pc[k], average='macro'):.3f}" for b, k in
                           ((b, (BIN(Cte.n_snr10) == b).to_numpy()) for b in SNRB)) + "\n" + T.to_string())
        ya = A.cls.map(CL.index).to_numpy(); pa = clf.predict(A[COLS])
        L.append(f"A macro F1 {f1_score(ya, pa, average='macro'):.3f}; eq->su {np.mean(pa[ya == 0] == 2):.3f}, "
                 f"px->su {np.mean(pa[ya == 1] == 2):.3f}, su->eq {np.mean(pa[ya == 2] == 0):.3f}, su->px {np.mean(pa[ya == 2] == 1):.3f}")
        pb = clf.predict(sm[COLS])
        L.append(f"B (summit, random {rnd.sum()}): su {np.mean(pb[rnd] == 2):.3f}, eq {np.mean(pb[rnd] == 0):.3f}, px {np.mean(pb[rnd] == 1):.3f}; "
                 "by strength su/eq/px: " + ", ".join(
                     f"{b} {np.mean(pb[rnd & k] == 2):.2f}/{np.mean(pb[rnd & k] == 0):.2f}/{np.mean(pb[rnd & k] == 1):.2f}"
                     for b, k in ((b, (BIN(sm.n_snr10) == b).to_numpy()) for b in SNRB) if (rnd & k).sum()))
        pk = pd.Series(np.array(CL)[clf.predict(K[COLS])], index=K.index)
        L.append("K catalog shares: " + str(pk.value_counts(normalize=True).round(3).to_dict()) + "; by strength:\n" +
                 pd.crosstab(BIN(K.n_snr10).rename("n10"), pk.rename("pred"), normalize="index").round(3).to_string() + "\n")
    out = "\n".join(L)
    open(os.path.join(EN, f"coverage_diag{'' if CONSISTENT else '_all'}.txt"), "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
