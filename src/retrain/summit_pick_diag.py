"""Do picker P/S probabilities and moveout separate summit-area earthquakes from surface events? Diagnostic.

With travel-time-consistent PNSN matching the deployed model still calls ~10% of the PNSN eq within 10 km of the summit
su. The deployed picker features are counts and medians (nS, nE, nP, ps_share, sp_med, p_slowness, p_corr). Here the
per-station picker maxima in picks.csv (volpick, stead, a4; window tref-20 .. +40 s) are summarised per event as
probabilities instead, plus the P moveout misfit, and scored on the consistent PNSN matches within 10 km of the summit
(strength_diag_feats.pkl C, 2010-2022; training events already left out):
  1  single-feature AUC, eq vs su, for the deployed and the new features
  2  the deployed model's summit eq -> su errors: feature medians against eq it got right and against su
  3  summit specialist eq vs su (HGB, train <= 2018, test 2019-2022): the 21 deployed features against 21 + new
PNSN summit labels are not clean either (memory: high-elevation PNSN eq that look su), so the ceiling is below 1.

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/summit_pick_diag.py
Out: /data/wsd01/ak287/event_net/summit_pick_diag.txt
"""
import os, sys
from multiprocessing import get_context
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strength_diag import EN, RELABEL, MATCH, CL, Q, AMP, PICK, BIN    # noqa: E402

COLS = Q + AMP + PICK
NEW = ["vP_mean", "vS_mean", "vS_minus_P", "vP_top3", "vS_top3", "fS03", "fP03", "sP_mean", "sS_mean",
       "a4P_mean", "a4E_mean", "a4E_minus_P", "p_resid", "p_vapp"]
MAXD = 10


def extra(args):
    """Per-event picker probabilities over the stations with SNR >= 6 dB, as event_feats merges them."""
    from pick_summit import STATIONS, km, WIN_PRE
    day, keep = args
    d = os.path.join(RELABEL, day)
    q = pd.read_csv(os.path.join(d, "qxn.csv")).query("model == 'v13' and id in @keep")
    pk = pd.read_csv(os.path.join(d, "picks.csv"))
    for c in ["volpick_P", "volpick_S", "stead_P", "stead_S", "a4_P", "a4_E"]:
        pk[c + "w"] = pk[c].where(pk[c + "_t"].between(WIN_PRE - 20, WIN_PRE + 40), 0.0)
    m = q.merge(pk, on=["id", "station"], how="left").join(pd.DataFrame(STATIONS, index=["la", "lo", "el"]).T, on="station")
    rows = []
    for i, x in m.groupby("id"):
        s = x[x.snr_db >= 6]
        if not len(s):
            s = x.nlargest(1, "amp")
        top = x.nlargest(3, "amp")
        r = dict(id=i, vP_mean=s.volpick_Pw.mean(), vS_mean=s.volpick_Sw.mean(), vP_top3=top.volpick_Pw.mean(),
                 vS_top3=top.volpick_Sw.mean(), fS03=(s.volpick_Sw >= 0.3).mean(), fP03=(s.volpick_Pw >= 0.3).mean(),
                 sP_mean=s.stead_Pw.mean(), sS_mean=s.stead_Sw.mean(), a4P_mean=s.a4_Pw.mean(), a4E_mean=s.a4_Ew.mean())
        r["vS_minus_P"], r["a4E_minus_P"] = r["vS_mean"] - r["vP_mean"], r["a4E_mean"] - r["a4P_mean"]
        g = x[x.volpick_Pw >= 0.3]
        r["p_resid"] = r["p_vapp"] = np.nan
        if len(g) >= 4:
            ref = x.loc[x.amp.idxmax()]
            dd, tt = np.asarray(km(g.la, g.lo, ref.la, ref.lo), float), g.volpick_P_t.to_numpy()
            if np.ptp(dd) > 0:
                b, a = np.polyfit(dd, tt, 1)
                r["p_resid"] = float(np.median(np.abs(tt - (a + b * dd))))   # P-time misfit to a plane moveout, s
                r["p_vapp"] = 1 / b if b > 0.02 else 50.0                     # apparent velocity, km/s (cap)
        rows.append(r)
    return pd.DataFrame(rows)


def auc(y, x):
    from sklearn.metrics import roc_auc_score
    k = np.isfinite(x)
    a = roc_auc_score(y[k], x[k]) if k.sum() > 20 and len(set(y[k])) == 2 else np.nan
    return max(a, 1 - a), k.mean()


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    X = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))
    C = X["C"].reset_index(drop=True)
    P = pd.read_csv(MATCH)[["evid", "t"]]
    t0 = pd.to_datetime(C.evid.map(P.set_index("evid").t), utc=True, format="ISO8601")
    tr = pd.to_datetime(C.tref, utc=True, format="ISO8601")
    dt = (tr - t0).dt.total_seconds()
    tp = np.where(C.etype == "su", 0, np.hypot(C.dist.fillna(0), 8) / 6.0)
    C = C[(dt >= tp - 8) & (dt <= tp + 12) & (C.dist <= MAXD) & C.etype.isin(["eq", "su"])].copy()
    C["day"] = tr[C.index].dt.strftime("%Y-%m-%d")
    f = os.path.join(EN, "summit_pick_extra.pkl")
    if not os.path.exists(f):
        jobs = [(d, set(g.id)) for d, g in C.groupby("day")]
        with get_context("spawn").Pool(int(os.environ.get("PROCS", 12))) as p:
            pd.to_pickle(pd.concat(p.map(extra, jobs, chunksize=4)), f)
    C = C.merge(pd.read_pickle(f), on="id")
    y = (C.etype == "eq").to_numpy().astype(int)
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    C["pred"] = np.array(CL)[clf.predict(C[COLS])]
    L = [f"summit (<= {MAXD} km) consistent PNSN matches 2010-22: {C.etype.value_counts().to_dict()}",
         "deployed model, PNSN type x prediction:\n" + pd.crosstab(C.etype, C.pred, normalize="index").round(3).to_string(),
         "eq -> su by strength: " + C[C.etype == "eq"].groupby(BIN(C.n_snr10), observed=True).pred.apply(
             lambda p: f"{(p == 'su').mean():.3f} (n={len(p)})").to_dict().__str__(), "",
         "1  single-feature AUC eq vs su (coverage):"]
    for c in COLS + NEW:
        a, cov = auc(y, C[c].to_numpy(float))
        L.append(f"  {'new ' if c in NEW else '    '}{c:14s} {a:.3f} ({cov:.2f})")
    g = {"eq right": C[(C.etype == "eq") & (C.pred == "eq")], "eq -> su": C[(C.etype == "eq") & (C.pred == "su")],
         "su right": C[(C.etype == "su") & (C.pred == "su")]}
    L += ["", "2  medians: deployed summit eq -> su errors against eq right and su:",
          pd.DataFrame({k: v[["n_snr10", "top_d_summit", "mag"] + PICK + NEW].median() for k, v in g.items()}).round(3).to_string()
          + "\n  n " + str({k: len(v) for k, v in g.items()}), ""]
    tr_, te_ = C[C.year <= 2018], C[C.year >= 2019]
    L.append(f"3  summit specialist eq vs su, train <= 2018 {tr_.etype.value_counts().to_dict()}, "
             f"test 2019-22 {te_.etype.value_counts().to_dict()}")
    yt = (te_.etype == "eq").to_numpy()
    dep = te_.pred.to_numpy()
    L.append(f"  deployed 3-class model:  eq->su {np.mean(dep[yt] == 'su'):.3f}, su->eq {np.mean(dep[~yt] == 'eq'):.3f}")
    for name, cols in {"21 deployed": COLS, "21 + new": COLS + NEW, "pick only (7+new)": PICK + NEW}.items():
        yy = (tr_.etype == "eq").to_numpy().astype(int)
        w = 1 / pd.Series(yy).map(pd.Series(yy).value_counts()).to_numpy()
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=0).fit(tr_[cols], yy, sample_weight=w)
        p = m.predict(te_[cols]).astype(bool)
        a, _ = auc(yt.astype(int), m.predict_proba(te_[cols])[:, 1])
        L.append(f"  {name:20s} AUC {a:.3f}  eq->su {np.mean(~p[yt]):.3f}, su->eq {np.mean(p[~yt]):.3f}")
    out = "\n".join(L)
    open(os.path.join(EN, "summit_pick_diag.txt"), "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
