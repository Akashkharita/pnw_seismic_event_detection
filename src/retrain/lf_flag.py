"""Which summit su could be low-frequency earthquakes? A flag, not a relabel.

summit_pick_diag / summit_eq_review / summit_eqt: ~12% of PNSN earthquakes within 10 km of the summit get su from the
deployed model; they are low-frequency (FI ~ -0.75, su -0.86, eq -0.17) but have P and S phases (volpick) with eq-like
S-P. A binary model is fit on the events the deployed model calls su within 10 km of the summit (consistent PNSN
matches, 2010-2022): PNSN eq (1) against PNSN su (0). Feature sets:
  F21      the deployed 21 features
  F21+pk   plus the picker probabilities of summit_pick_diag (summit_pick_extra.pkl)
  +env     plus env-loc envelope shape from the location run (rise = peak - onset, spread = centroid - onset,
           medians over stations) and the 6/3 Hz AmpLoc amplitude ratio; only events the location run reached
Scored by leave-years-out CV (5 folds of whole years): AUC, and at the threshold that keeps PNSN su false flags at
5% and 10%, the share of PNSN eq flagged.

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/lf_flag.py
Out: /data/wsd01/ak287/event_net/lf_flag.txt
"""
import os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from strength_diag import EN, MATCH, CL, Q, AMP, PICK, BIN     # noqa: E402
from summit_pick_diag import NEW                                # noqa: E402

LOC = "/data/wsd01/ak287/locate/days"
COLS = Q + AMP + PICK
ENV = ["env_rise", "env_spread", "env_snr", "amp_63"]


def env_feats(C):
    rows = []
    for day, g in C.groupby("day"):
        d = os.path.join(LOC, day)
        if not os.path.exists(os.path.join(d, "DONE")):
            continue
        e = pd.read_csv(os.path.join(d, "env_times.csv"))
        e = e[e.id.isin(g.id)]
        a = pd.read_csv(os.path.join(d, "amps.csv"))
        a = a[a.id.isin(g.id) & (a.snr >= 3)]
        r = e.assign(rise=e.t_env_peak - e.t_env_onset, spread=e.t_env_centroid - e.t_env_onset).groupby("id").agg(
            env_rise=("rise", "median"), env_spread=("spread", "median"), env_snr=("peak_over_noise", "median"))
        p = a.pivot_table(index=["id", "nslc"], columns="freq", values="amp", aggfunc="max").dropna()
        if len(p) and 3 in p.columns and 6 in p.columns:
            r = r.join(np.log10(p[6] / p[3]).groupby("id").median().rename("amp_63"), how="outer")
        rows.append(r.reset_index())
    return pd.concat(rows) if rows else pd.DataFrame(columns=["id"] + ENV)


def main():
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.metrics import roc_auc_score
    C = pd.read_pickle(os.path.join(EN, "strength_diag_feats.pkl"))["C"].reset_index(drop=True)
    P = pd.read_csv(MATCH)[["evid", "t"]].drop_duplicates("evid").set_index("evid")
    t0 = pd.to_datetime(C.evid.map(P.t), utc=True, format="ISO8601")
    tr = pd.to_datetime(C.tref, utc=True, format="ISO8601")
    tp = np.where(C.etype == "su", 0, np.hypot(C.dist.fillna(0), 8) / 6.0)
    dt = (tr - t0).dt.total_seconds()
    C = C[(dt >= tp - 8) & (dt <= tp + 12) & (C.dist <= 10) & C.etype.isin(["eq", "su"])].copy()
    C["day"] = tr[C.index].dt.strftime("%Y-%m-%d")
    clf = pd.read_pickle("/data/wsd01/ak287/live/model.pkl")
    C = C[np.array(CL)[clf.predict(C[COLS])] == "su"]
    C = C.merge(pd.read_pickle(os.path.join(EN, "summit_pick_extra.pkl")), on="id", how="left")
    C = C.merge(env_feats(C), on="id", how="left")
    y = (C.etype == "eq").to_numpy().astype(int)
    D = pd.read_csv(os.path.join(HERE, "..", "..", "data", "label_rules", "pnsn_eq_100km.csv"))[["id", "depth"]]
    C["depth"] = C.evid.map(D.set_index("id").depth)
    L = [f"summit (<= 10 km) events the deployed model calls su: PNSN eq {y.sum()}, PNSN su {(1 - y).sum()}; "
         f"with location-run envelopes: eq {y[C.env_rise.notna()].sum()}, su {(1 - y)[C.env_rise.notna()].sum()}",
         "medians:\n" + C.groupby("etype")[ENV + ["n_snr10", "nS", "sp_med", "vP_mean", "vS_mean", "p_resid", "a4E_mean"]].median().round(3).to_string(), ""]
    years = np.array(sorted(C.year.unique()))
    fold = {yr: i % 5 for i, yr in enumerate(years)}
    F = C.year.map(fold).to_numpy()

    def cv(D, cols):
        yy = (D.etype == "eq").to_numpy().astype(int); p = np.full(len(D), np.nan)
        f = D.year.map(fold).to_numpy()
        for k in range(5):
            tr_, te_ = f != k, f == k
            if te_.sum() == 0 or len(set(yy[tr_])) < 2:
                continue
            w = 1 / pd.Series(yy[tr_]).map(pd.Series(yy[tr_]).value_counts()).to_numpy()
            m = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, max_depth=4, random_state=0)
            p[te_] = m.fit(D[cols][tr_], yy[tr_], sample_weight=w).predict_proba(D[cols][te_])[:, 1]
        s = f"AUC {roc_auc_score(yy, p):.3f}"
        for fp in (0.05, 0.10):
            th = np.quantile(p[yy == 0], 1 - fp)
            s += f"; su flagged {fp:.0%} -> eq flagged {np.mean(p[yy == 1] >= th):.2f}"
        return s, p

    E = C[C.env_rise.notna()]
    for name, D_, cols in [("F21", C, COLS), ("F21+pk", C, COLS + NEW), ("F21 (env subset)", E, COLS),
                           ("F21+pk (env subset)", E, COLS + NEW), ("F21+pk+env", E, COLS + NEW + ENV), ("env only", E, ENV)]:
        s, p = cv(D_, cols)
        L.append(f"{name:22s} n={len(D_)}  {s}")
        if name == "F21+pk":
            C["p_lf"] = p
    th = np.quantile(C.p_lf[C.etype == "su"], 0.95)
    q = C[C.etype == "eq"]
    L += ["", "F21+pk at 5% su flagged: share of PNSN eq flagged by PNSN depth:",
          q.groupby(pd.cut(q.depth, [-5, -1.5, 0, 2, 30]), observed=True).p_lf.apply(lambda v: f"{np.mean(v >= th):.2f} (n={len(v)})").to_string(),
          "by strength (stations >= 10 dB), eq flagged / su flagged:",
          C.groupby(BIN(C.n_snr10), observed=True).apply(lambda g: f"{np.mean(g.p_lf[g.etype == 'eq'] >= th):.2f} / "
                                                         f"{np.mean(g.p_lf[g.etype == 'su'] >= th):.2f} (n {(g.etype == 'eq').sum()}/{(g.etype == 'su').sum()})").to_string()]
    out = "\n".join(L)
    open(os.path.join(EN, "lf_flag.txt"), "w").write(out + "\n")
    print(out)


if __name__ == "__main__":
    main()
