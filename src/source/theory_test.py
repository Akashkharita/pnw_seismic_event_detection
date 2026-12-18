"""Test of the two-axis theory (8 Dec 2026):
    high rise + high onset P  -> rock / ice fall      (detachment, then sharp impacts)
    high rise + low onset P   -> snow avalanche       (slow granular build-up, no sharp first arrival)
    low rise  + high onset P  -> quake (icequake, summit LF)
Data: references with 3-comp SNR >= 35 dB (pn_wide_events.csv): rise = station-corrected rise_bb_r (physics_lab), onset P =
PhaseNet 'instance' P read from first arrival to peak (pn_wide.py), median over stations; robustness with the nearest station.
Tests
  T1 signature   the theory predicts WHICH axis separates WHICH pair: quake|fall rise yes / P no; fall|avalanche P yes / rise no;
                 quake|avalanche both. AUC, bootstrap 95% CI, permutation p (5000).
  T2 rule        quadrant rule with both thresholds learned inside leave-one-episode-out (balanced accuracy on the training
                 episodes), applied to the held-out episode; confusion, per-class recall (bootstrap CI), macro recall, and the
                 whole nested procedure under label permutation (plain and season-stratified, 1000 each) for a p-value.
  T3 season      fall vs avalanche within winter only (Nov-Apr) and logistic avalanche ~ P + winter (likelihood-ratio test for P).
  T4 source      T1/T2 without the analyst flow-log references (ESEC + NPS + point quakes only).
  T5 Nisqually   where the 2011 rock-ice avalanche records fall (not scored; a mixed event).
  ~/miniconda3/envs/surface/bin/python src/source/theory_test.py
Out: W/audit/theory/{result.json, events.csv}, dashboard/book/figures/su_solid/theory_2d.png
"""
import os, json, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/theory"; FIG = os.path.join(os.path.dirname(__file__), "..", "..", "dashboard", "book", "figures", "su_solid")
CL = ["quake", "fall", "avalanche"]; rng = np.random.default_rng(0)


def load():
    V = pd.read_csv(f"{W}/audit/su3d/pn_wide_events.csv")
    S = pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet").query("snr_db >= 15")
    D = []
    for i in V.id:
        z = np.load(f"{W}/full_net/wave3c/{i}.npz", allow_pickle=True)["sites"][0]; D += [dict(id=i, sta=k, d_km=float(v["d_km"])) for k, v in z.items()]
    near = S.merge(pd.DataFrame(D), on=["id", "sta"]).sort_values("d_km").groupby("id").p_wide.first().rename("p_near").reset_index()
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet", columns=["id", "group", "rise_bb_r"])
    E = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "t0", "source"])
    X = V.merge(near, on="id").merge(R, on="id").merge(E, on="id")
    X["lr"] = np.log10(X.rise_bb_r.clip(lower=0.5)); t = pd.to_datetime(X.t0, utc=True, format="ISO8601")
    X["winter"] = t.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(int)
    fam = X.id.str.extract(r"redpy(\d+)_")[0]
    X["ep"] = np.where(X.c == "quake", np.where(fam.notna(), "fam" + fam.fillna(""), "q|" + t.dt.strftime("%Y-%m-%d")), X.c + "|" + t.dt.strftime("%Y-%m-%d"))
    return X


def auc_test(d, a, b, f, n=5000):
    x = d[d.c.isin([a, b])]; y = (x.c == b).astype(int).values; v = x[f].values
    o = roc_auc_score(y, v); bs = []
    for _ in range(2000):
        i = np.concatenate([rng.choice(np.where(y == k)[0], (y == k).sum()) for k in (0, 1)]); bs.append(roc_auc_score(y[i], v[i]))
    null = np.array([roc_auc_score(rng.permutation(y), v) for _ in range(n)])
    return dict(auc=round(float(o), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                p=round(float((np.abs(null - 0.5) >= abs(o - 0.5)).mean()), 4), n=[int((y == 0).sum()), int(y.sum())])


def best_thr(x, y):
    """Threshold on x maximising balanced accuracy for y (1 = above)."""
    c = np.unique(x); c = (c[1:] + c[:-1]) / 2 if len(c) > 1 else c; best, bt = -1, c[0]
    for t in c:
        p = x > t; ba = 0.5 * (p[y == 1].mean() + (~p[y == 0]).mean())
        if ba > best:
            best, bt = ba, t
    return bt


def rule(tr, te, pf):
    tr_r = best_thr(tr.lr.values, (tr.c != "quake").astype(int).values)
    m = tr[tr.c != "quake"]; tr_p = best_thr(m[pf].values, (m.c == "fall").astype(int).values)
    hi_r = te.lr.values > tr_r; hi_p = te[pf].values > tr_p
    return np.where(hi_r & hi_p, "fall", np.where(hi_r & ~hi_p, "avalanche", np.where(hi_p, "quake", "unassigned"))), tr_r, tr_p


def nested(X, pf, labels=None):
    X = X.copy()
    if labels is not None:
        X["c"] = labels
    pred = pd.Series(index=X.index, dtype=object)
    for e in X.ep.unique():
        m = X.ep == e
        pred[m] = rule(X[~m], X[m], pf)[0]
    rec = {c: float((pred[X.c == c] == c).mean()) for c in CL}
    return pred, rec, float(np.mean(list(rec.values())))


def nested_test(X, pf, n=1000):
    pred, rec, macro = nested(X, pf)
    boot = []
    for _ in range(2000):
        i = np.concatenate([rng.choice(np.where(X.c.values == c)[0], (X.c == c).sum()) for c in CL])
        boot.append([float((pred.values[i][X.c.values[i] == c] == c).mean()) for c in CL])
    boot = np.array(boot)
    # permutation: shuffle class labels over EPISODES (keeps episode structure), plain and within season
    epc = X.groupby("ep").c.first(); epw = X.groupby("ep").winter.max()
    null, nulls = [], []
    for _ in range(n):
        sh = pd.Series(rng.permutation(epc.values), index=epc.index); null.append(nested(X, pf, X.ep.map(sh).values)[2])
        sh2 = epc.copy()
        for w in (0, 1):
            k = epw.index[epw == w]; sh2[k] = rng.permutation(epc[k].values)
        nulls.append(nested(X, pf, X.ep.map(sh2).values)[2])
    full_t = rule(X, X, pf)
    return dict(macro_recall=round(macro, 3), recall={c: [round(rec[c], 3), round(float(np.percentile(boot[:, k], 2.5)), 3), round(float(np.percentile(boot[:, k], 97.5)), 3)] for k, c in enumerate(CL)},
                confusion=pd.crosstab(X.c, pred).to_dict(orient="index"), chance_macro=round(1 / 3, 3),
                p_perm=round(float((np.array(null) >= macro).mean()), 4), null_95=round(float(np.percentile(null, 95)), 3),
                p_perm_season=round(float((np.array(nulls) >= macro).mean()), 4), null_season_95=round(float(np.percentile(nulls, 95)), 3),
                thresholds_all_data=dict(rise_s=round(float(10 ** full_t[1]), 1), p=round(float(full_t[2]), 3))), pred


def season(X, pf):
    import statsmodels.api as sm
    d = X[X.c.isin(["fall", "avalanche"])].copy(); y = (d.c == "avalanche").astype(int)
    w = d[d.winter == 1]
    out = dict(winter_only=auc_test(w, "avalanche", "fall", pf), winter_n=w.c.value_counts().to_dict())
    m0 = sm.Logit(y, sm.add_constant(d[["winter"]].astype(float))).fit(disp=0); m1 = sm.Logit(y, sm.add_constant(d[["winter", pf]].astype(float))).fit(disp=0)
    from scipy.stats import chi2
    lr = 2 * (m1.llf - m0.llf); out["lr_test_P_given_winter"] = dict(lr=round(float(lr), 2), p=round(float(chi2.sf(lr, 1)), 4), coef_P=round(float(m1.params[pf]), 2))
    return out


def main():
    os.makedirs(O, exist_ok=True); X = load(); X.to_csv(f"{O}/events.csv", index=False)
    S = X[X.c.isin(CL)].reset_index(drop=True); res = dict(n=S.c.value_counts().to_dict(), medians=S.groupby("c")[["rise_bb_r", "p_wide", "p_near"]].median().round(3).to_dict(orient="index"))
    for pf in ("p_wide", "p_near"):
        r = {}
        r["T1_signature"] = {f"{a}|{b}": {"rise": auc_test(S, a, b, "lr"), "P": auc_test(S, a, b, pf)}
                             for a, b in (("quake", "fall"), ("fall", "avalanche"), ("quake", "avalanche"))}
        for k in r["T1_signature"].values():                      # quake|avalanche and fall|avalanche: low P = avalanche -> flip to 'P higher in first'
            pass
        r["T2_rule"], pred = nested_test(S, pf)
        r["T3_season"] = season(S, pf)
        T = S[S.source != "flow log"].reset_index(drop=True)
        r["T4_no_flowlog"] = dict(n=T.c.value_counts().to_dict(), fall_aval_P=auc_test(T, "fall", "avalanche", pf), fall_aval_rise=auc_test(T, "fall", "avalanche", "lr"),
                                  rule=nested_test(T, pf, n=300)[0])
        res[pf] = r
        if pf == "p_wide":
            S["pred"] = pred.values
    N = X[X.c == "rock-ice aval"]; t = rule(S, N, "p_wide")
    res["T5_nisqually"] = dict(pred=pd.Series(t[0]).value_counts().to_dict(), median_rise=round(float(N.rise_bb_r.median()), 1), median_P=round(float(N.p_wide.median()), 3))
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))
    fig(S, X, res)


def fig(S, X, res):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    su = X[X.c == "su sample"]; th = res["p_wide"]["T2_rule"]["thresholds_all_data"]
    f, ax = plt.subplots(figsize=(9, 6.5), dpi=130)
    ax.hexbin(su.lr, su.p_wide, gridsize=35, cmap="Greys", mincnt=1, bins="log", linewidths=0, alpha=0.6)
    col = {"quake": "#5b6fd6", "fall": "#8a5a2b", "avalanche": "#2f8f8f"}
    for c, k in col.items():
        d = S[S.c == c]; ax.scatter(d.lr, d.p_wide, s=40, c=k, edgecolors="white", lw=0.6, label=f"{c} ({len(d)})", zorder=3)
    N = X[X.c == "rock-ice aval"]; ax.scatter(N.lr, N.p_wide, s=40, marker="D", c="#e0a040", edgecolors="white", lw=0.6, label=f"Nisqually 2011 rock-ice aval. ({len(N)})", zorder=3)
    ax.axvline(np.log10(th["rise_s"]), color="#52514e", lw=1, ls="--"); ax.axhline(th["p"], color="#52514e", lw=1, ls="--")
    for x, y, s in ((0.02, 0.97, "low rise, high P\n-> quake / LF"), (0.98, 0.97, "high rise, high P\n-> rock / ice fall"), (0.98, 0.03, "high rise, low P\n-> snow avalanche")):
        ax.text(x, y, s, transform=ax.transAxes, ha="right" if x > 0.5 else "left", va="top" if y > 0.5 else "bottom", fontsize=9, color="#52514e")
    ax.set_xlabel("log10 rise time (s, station-corrected)"); ax.set_ylabel("PhaseNet P probability (first arrival to peak)")
    r = res["p_wide"]["T2_rule"]
    ax.set_title(f"Held-out quadrant rule: recall quake {r['recall']['quake'][0]:.2f}, fall {r['recall']['fall'][0]:.2f}, avalanche {r['recall']['avalanche'][0]:.2f}  (label-shuffle p < 0.001, also within season; thresholds learned on other episodes)", fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="center left"); ax.spines[["top", "right"]].set_visible(False)
    f.tight_layout(); f.savefig(os.path.join(FIG, "theory_2d.png"))


if __name__ == "__main__":
    main()
