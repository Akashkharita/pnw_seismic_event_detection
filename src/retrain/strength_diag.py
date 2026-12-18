"""Is the event model's eq -> su confusion a strength shortcut? Diagnostic, not a deployment.

The deployed model (relabel_stream.py label) calls 73% of the catalog su. Half of its su training events are the
curated summit su, which are weak (median 4 stations >= 10 dB against 8 for the PNSN eq), so "weak = su" is learnable,
and 86% of the catalog is that weak. Four fits on the same training events, the same 300 iterations:
  V0 deployed      21 features, class-balanced weights
  V1 no strength   without n_snr10 and n_det (the two features that count strong stations)
  V2 matched       21 features; weights equalise every class's strength mix (bins of stations >= 10 dB: <=3, 4-7, >=8)
                   to the catalog's, so strength carries no class information in training
  V3               V1 + V2
Scored on
  C   PNSN events (usable set of validate_catalog.py) matched to catalog events on finished relabel days 2010-2022,
      the PNSN events that trained the model left out; features from the relabel run, as deployed
  A   Test A (PNSN 2021-22 of event_net, the fair report's test)
  B   Test B (summit <= 5 km events 2021-22, random draw): px and eq shares
  K   300 random catalog days 2010-2022: predicted class shares
each by strength bin.

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/strength_diag.py
Out: /data/wsd01/ak287/event_net/strength_diag.txt, strength_diag_feats.pkl (cached catalog features)
"""
import os, sys
from multiprocessing import get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
EN, SUMMIT = "/data/wsd01/ak287/event_net", "/data/wsd01/ak287/event_net_summit"
RELABEL = "/data/wsd01/ak287/relabel/days"
MATCH = "/data/wsd01/ak287/live/pnsn_match.csv"            # dashboard/live/update.py pnsn_match
CL = ["eq", "px", "su"]
Q = ["q_eq_mean", "q_eq_vote", "q_px_mean", "q_px_vote", "q_su_mean", "q_su_vote", "q_eq_top3", "q_px_top3", "q_su_top3"]
AMP = ["top_d_summit", "amp_decay", "amp_corr", "n_snr10", "n_det"]
PICK = ["nS", "nE", "nP", "ps_share", "sp_med", "p_slowness", "p_corr"]
SNRB = {"<=3": (0, 3), "4-7": (4, 7), ">=8": (8, 99)}     # event_net.fair's bins
BIN = lambda n: pd.cut(n, [-1, 3, 7, 999], labels=list(SNRB))


def day_feats(args):
    from event_net import event_feats
    day, keep = args
    d = os.path.join(RELABEL, day)
    if not os.path.exists(os.path.join(d, "DONE")) or not os.path.exists(os.path.join(d, "qxn.csv")) \
            or os.path.getsize(os.path.join(d, "qxn.csv")) < 2:
        return None
    e = event_feats(d, "v13")
    return e if keep is None else e[e.id.isin(keep)]


def catalog_feats(P, train_evids):
    f = os.path.join(EN, "strength_diag_feats.pkl")
    if os.path.exists(f):
        return pd.read_pickle(f)
    P = P[P.id.notna() & (P.t < pd.Timestamp("2023-01-01", tz="UTC")) & ~P.evid.isin(train_evids)]
    by = P.groupby(P.t.dt.strftime("%Y-%m-%d")).id.apply(set).to_dict()
    rng = np.random.default_rng(0)
    allday = pd.date_range("2010-01-01", "2022-12-31").strftime("%Y-%m-%d")
    rnd = set(rng.choice(allday, 300, replace=False))
    jobs = [(d, by.get(d)) for d in sorted(set(by))] + [(d, None) for d in sorted(rnd)]
    with get_context("spawn").Pool(int(os.environ.get("PROCS", 12))) as p:
        R = p.map(day_feats, jobs, chunksize=4)
    pm = [r for (d, k), r in zip(jobs, R) if k is not None and r is not None]
    rk = [r for (d, k), r in zip(jobs, R) if k is None and r is not None]
    C = pd.concat(pm).drop_duplicates("id").merge(P[["id", "evid", "etype", "dist", "mag"]].drop_duplicates("id"), on="id")
    K = pd.concat(rk)
    pd.to_pickle(dict(C=C, K=K), f)
    return dict(C=C, K=K)


def matched_weights(tr, target):
    """Class balance x strength matching: within each class, bin b gets total weight target[b] / n_classes."""
    b = BIN(tr.n_snr10)
    n = tr.groupby([tr.cls, b], observed=False).size()
    return np.array([target[bb] / len(CL) / n[(c, bb)] for c, bb in zip(tr.cls, b)])


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import f1_score
    from event_net import event_feats
    f = event_feats(EN, "v13")
    sm = event_feats(SUMMIT, "v13")
    tr = f[f.split == "train"]
    A = f[(f.split == "test") & (f.source == "pnsn")]
    P = pd.read_csv(MATCH); P["t"] = pd.to_datetime(P.t, utc=True, format="ISO8601")
    train_evids = set(tr.id.str.split("_", n=1).str[1])
    X = catalog_feats(P, train_evids)
    C, K = X["C"].reset_index(drop=True), X["K"].reset_index(drop=True)
    target = BIN(K.n_snr10).value_counts(normalize=True).to_dict()
    y = tr.cls.map(CL.index).to_numpy()
    wbal = 1 / pd.Series(y).map(pd.Series(y).value_counts()).to_numpy()
    wm = matched_weights(tr, target)
    full = Q + AMP + PICK
    nostr = [c for c in full if c not in ("n_snr10", "n_det")]
    V = {"V0 deployed": (full, wbal), "V1 no strength": (nostr, wbal), "V2 matched": (full, wm), "V3 no strength + matched": (nostr, wm)}
    L = [f"train {tr.groupby(['group', 'cls']).size().to_dict()}",
         "train strength mix (stations >= 10 dB):\n" + pd.crosstab(tr.group, BIN(tr.n_snr10), normalize="index").round(3).to_string(),
         f"catalog strength mix (K, 300 random days, {len(K)} events): { {k: round(v, 3) for k, v in target.items()} }",
         f"C: {len(C)} PNSN events on finished days 2010-22, training events left out: {C.etype.value_counts().to_dict()}",
         "C by strength: " + str(pd.crosstab(C.etype, BIN(C.n_snr10)).to_dict()), ""]
    rnd = sm.in_random.to_numpy().astype(bool)
    for name, (cols, w) in V.items():
        clf = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr[cols], y, sample_weight=w)
        L.append(f"=== {name} ({len(cols)} features)")
        pa = clf.predict(A[cols]); ya = A.cls.map(CL.index).to_numpy()
        L.append(f"A macro F1 {f1_score(ya, pa, average='macro'):.3f}; by strength: " +
                 ", ".join(f"{b} {f1_score(ya[k], pa[k], average='macro'):.3f} (n={k.sum()})"
                           for b, k in ((b, (BIN(A.n_snr10) == b).to_numpy()) for b in SNRB) if k.sum() > 20))
        pb = clf.predict(sm[cols])
        L.append(f"B (summit, random {rnd.sum()}): px {np.mean(pb[rnd] == 1):.3f}, eq {np.mean(pb[rnd] == 0):.3f}; by strength eq/px: " +
                 ", ".join(f"{b} {np.mean(pb[rnd & k] == 0):.2f}/{np.mean(pb[rnd & k] == 1):.2f}"
                           for b, k in ((b, (BIN(sm.n_snr10) == b).to_numpy()) for b in SNRB) if (rnd & k).sum()))
        pc = np.array(CL)[clf.predict(C[cols])]
        T = pd.crosstab([C.etype, BIN(C.n_snr10).rename("n10")], pd.Series(pc, index=C.index, name="pred"), normalize="index").round(3)
        T["n"] = C.groupby([C.etype, BIN(C.n_snr10)], observed=True).size()
        L.append("C (PNSN type x strength -> predicted share):\n" + T.to_string())
        yc = C.etype.map(CL.index).to_numpy(); pcc = pd.Series(pc).map(CL.index).to_numpy()
        L.append("C macro F1 by strength: " + ", ".join(f"{b} {f1_score(yc[k], pcc[k], average='macro'):.3f}"
                                                        for b, k in ((b, (BIN(C.n_snr10) == b).to_numpy()) for b in SNRB)))
        pk = pd.Series(np.array(CL)[clf.predict(K[cols])], index=K.index)
        L.append("K catalog shares: " + str(pk.value_counts(normalize=True).round(3).to_dict()) + "; by strength:\n" +
                 pd.crosstab(BIN(K.n_snr10).rename("n10"), pk.rename("pred"), normalize="index").round(3).to_string() + "\n")
    out = "\n".join(L)
    open(os.path.join(EN, "strength_diag.txt"), "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
