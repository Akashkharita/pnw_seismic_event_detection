"""Blind test of the two-axis theory on Wes Thelen's Oct-Nov 2026 Rainier labels (8 Dec 2026).

Wes's pensive labels (data/pensive_labels_20261204.csv, 1 Oct - 2 Dec 2026) were made by eye, independently of our rule and
of our references (all references are 2010-2025), and fall in the season our references lack (autumn).
Events: Rainier subnet, one row per (signal start, label); no location is given, so every event is placed at the summit
(46.8529, -121.7604) and fetch3c takes the nearest 3-comp stations within 15 km of the summit; t0 = Wes's signal start.
Features, measured identically on the references (env_store, audit/su3d/pn_wide_stations.parquet) and on Wes's events
(pn_wide.one; stations with SNR >= 15 dB; event value = median over stations):
  rise = t_peak - t_first (s),  P = p_wide (PhaseNet 'instance' P from first arrival - 3 s to peak + 2 s),  snr = snr_db
The rule is REFIT on the references with these features (rise_bb_r, used for the catalog labels, needs the network
envelopes, which do not exist for 2026): step 1 logistic(log10 rise) quake vs MM; step 2 logistic(P) fall vs avalanche on
refs with snr >= SNR_P. Same C = 1, balanced, standardised fit as theory_label. Labels at THR 0.7.
Wes classes: av = snow avalanche; eq, lf, iq, lp = quake-like; su = surface event; rs reported on its own (meaning to be
confirmed with Wes); infrasound 'Yes' = heard (C114: heard -> mostly falls).
Tests (fixed before looking):
  T1  quake-like (eq+lf+iq+lp) vs su: AUC of rise (MM longer), and rule step-1 labels per Wes class
  T2  av vs su: AUC of P (av lower); av vs heard: AUC of P (av lower); av vs quake-like: AUC of P
  T3  rule label table per Wes class (av expected avalanche-like, heard expected fall-like, eq/lf quake-like)
  robustness: SNR_P 25 vs 35; station median vs nearest station only
  ~/miniconda3/envs/surface/bin/python src/source/wes_blind.py events|analyse
Out: W/audit/wes_blind/{events.csv, ids.txt, pn_wide_stations.parquet, events_feat.csv, result.json}
"""
import os, sys, json
import numpy as np, pandas as pd
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/wes_blind"
REPO = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
SUMMIT = (46.8529, -121.7604)
REF = {"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche"}
WES = {"av": "av", "eq": "quake-like", "lf": "quake-like", "iq": "quake-like", "lp": "quake-like", "su": "su", "rs": "rs", "pe": "other"}
THR = 0.7


def events():
    os.makedirs(O, exist_ok=True)
    d = pd.read_csv(os.path.join(REPO, "data/pensive_labels_20261204.csv")); d = d[d.Subnet == "Rainier"]
    d = d.drop_duplicates(["Signal Start (UTC)", "Label"])
    E = pd.DataFrame(dict(id="wes" + d.ID.astype(str), t0=pd.to_datetime(d["Signal Start (UTC)"]).dt.tz_localize("UTC").astype(str),
                          lat=SUMMIT[0], lon=SUMMIT[1], label=d.Label.values, infra=d.Infrasound.values, dur=d.Duration.values))
    E.to_csv(f"{O}/events.csv", index=False); open(f"{O}/ids.txt", "w").write("\n".join(E.id))
    print(len(E), "events", E.label.value_counts().to_dict())


def _ev(st, snr_min=15):
    st = st[st.snr_db >= snr_min].assign(rise=lambda x: (x.t_peak - x.t_first).clip(lower=0.5))
    med = st.groupby("id").agg(P=("p_wide", "median"), rise=("rise", "median"), snr=("snr_db", "median"), n=("p_wide", "size"), tf=("t_first", "median"))
    near = st.loc[st.groupby("id").snr_db.idxmax()].set_index("id")[["p_wide", "rise", "snr_db"]].rename(columns={"p_wide": "P_best", "rise": "rise_best", "snr_db": "snr_best"})
    return med.join(near).reset_index()


def _auc(a, b):
    from sklearn.metrics import roc_auc_score
    a, b = np.asarray(a, float), np.asarray(b, float); a, b = a[~np.isnan(a)], b[~np.isnan(b)]
    if len(a) < 2 or len(b) < 2:
        return None
    rng = np.random.default_rng(0); bs = []
    y = np.r_[np.ones(len(a)), np.zeros(len(b))]; x = np.r_[a, b]; v = float(roc_auc_score(y, x))
    for _ in range(1000):
        i = rng.integers(0, len(a), len(a)); j = rng.integers(0, len(b), len(b))
        bs.append(roc_auc_score(y, np.r_[a[i], b[j]]))
    return dict(auc=round(v, 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], n=[len(a), len(b)])


def _run(R, Wv, pcol, rcol, snr_p):
    from theory_label import _fit, _p50
    lr = np.log10(R[rcol].values); ymm = (R.c != "quake").astype(int).values
    F = R[R.c.isin(["fall", "avalanche"]) & (R.snr >= snr_p)]; ya = (F.c == "avalanche").astype(int).values
    m1 = _fit(lr, ymm); m2 = _fit(F[pcol].values, ya)
    X = Wv.copy(); okP = (X.snr >= snr_p).values & X[pcol].notna().values
    X["p_mm"] = m1.predict_proba(np.log10(X[rcol].values).reshape(-1, 1))[:, 1]
    X["p_av"] = np.where(okP, m2.predict_proba(X[pcol].fillna(0).values.reshape(-1, 1))[:, 1], np.nan)
    X["p_quake"] = 1 - X.p_mm; X["p_fall"] = X.p_mm * (1 - X.p_av); X["p_avalanche"] = X.p_mm * X.p_av
    X["rule"] = np.select([X.p_quake >= THR, X.p_fall >= THR, X.p_avalanche >= THR, X.p_mm >= THR],
                          ["quake-like", "fall-like", "avalanche-like", np.where(okP, "MM mixed", "MM type ?")], "uncertain")
    # reference self-check with the same refit (in-sample) so the blind numbers can be read against it
    rself = dict(auc_rise_mm_vs_quake=_auc(R[R.c != "quake"][rcol], R[R.c == "quake"][rcol]),
                 auc_P_fall_vs_aval=_auc(F[F.c == "fall"][pcol], F[F.c == "avalanche"][pcol]))
    g = X.groupby("cls")
    out = dict(step1_rise_s_at_p05=round(10 ** _p50(m1), 2), step2_P_at_p05=round(_p50(m2), 3), n_refs_step2=[int((ya == 0).sum()), int(ya.sum())],
               refs_self=rself,
               T1_rise_su_vs_quake=_auc(X[X.cls == "su"][rcol], X[X.cls == "quake-like"][rcol]),
               T1_rise_av_vs_quake=_auc(X[X.cls == "av"][rcol], X[X.cls == "quake-like"][rcol]),
               T1_rise_rs_vs_quake=_auc(X[X.cls == "rs"][rcol], X[X.cls == "quake-like"][rcol]),
               T2_P_su_vs_av=_auc(X[okP & (X.cls == "su")][pcol], X[okP & (X.cls == "av")][pcol]),
               T2_P_heard_vs_av=_auc(X[okP & X.heard][pcol], X[okP & (X.cls == "av")][pcol]),
               T2_P_quake_vs_av=_auc(X[okP & (X.cls == "quake-like")][pcol], X[okP & (X.cls == "av")][pcol]),
               T2_P_heard_vs_unheard_su=_auc(X[okP & X.heard & (X.cls == "su")][pcol], X[okP & ~X.heard & (X.cls == "su")][pcol]),
               medians={c: dict(n=int(len(d)), n_Pok=int(okP[d.index.map(X.index.get_loc)].sum()), rise=round(float(d[rcol].median()), 1),
                                P=round(float(d[pcol].median()), 3), P_Pok=round(float(d[okP[d.index.map(X.index.get_loc)]][pcol].median()), 3) if okP[d.index.map(X.index.get_loc)].any() else None)
                        for c, d in g},
               heard=dict(n=int(X.heard.sum()), rise=round(float(X[X.heard][rcol].median()), 1), P=round(float(X[X.heard][pcol].median()), 3)),
               T3_rule_table=pd.crosstab(X.cls, X.rule).to_dict(orient="index"),
               T3_rule_table_Pok=pd.crosstab(X[okP].cls, X[okP].rule).to_dict(orient="index"),
               heard_rule=X[X.heard].rule.value_counts().to_dict(),
               av_events=X[X.cls == "av"][["id", "t0", rcol, pcol, "snr", "n", "rule", "p_avalanche", "p_fall", "p_quake"]].round(3).to_dict(orient="records"))
    return out, X


def analyse():
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    E = pd.read_csv(f"{O}/events.csv"); E["cls"] = E.label.map(WES).fillna("other"); E["heard"] = E.infra.eq("Yes")
    st = pd.read_parquet(f"{O}/pn_wide_stations.parquet"); Wv = _ev(st).merge(E, on="id")
    Rr = pd.read_csv(f"{W}/env_store/events.csv"); Rr = Rr[Rr.group.isin(REF)].assign(c=lambda x: x.group.map(REF))[["id", "c"]]
    R = _ev(pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet")).merge(Rr, on="id")
    res = dict(n_events=int(len(E)), n_with_features=int(len(Wv)), by_class_fetched=Wv.cls.value_counts().to_dict(),
               n_refs=R.c.value_counts().to_dict(), t_first_median_s=round(float(Wv.tf.median()), 1),
               t_first_iqr=[round(float(Wv.tf.quantile(q)), 1) for q in (0.25, 0.75)])
    main, X = _run(R, Wv, "P", "rise", 35.0); res["main_median_snrP35"] = main
    res["robust_snrP25"] = _run(R, Wv, "P", "rise", 25.0)[0]
    Rb = R.assign(snr=R.snr_best); Wb = Wv.assign(snr=Wv.snr_best)
    res["robust_best_station_snrP35"] = _run(Rb, Wb, "P_best", "rise_best", 35.0)[0]
    X.to_csv(f"{O}/events_feat.csv", index=False)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    {"events": events, "analyse": analyse}[sys.argv[1]]()
