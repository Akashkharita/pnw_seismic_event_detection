"""PhD physics lab, E4 (5 Dec 2026): reference separability on whole-network, velocity, station-reduced features.

Event values: physics_lab.py events.parquet (median over stations with SNR >= 15 of each feature, raw and reduced
'_r' = minus point-source station term, distance and SNR slopes). References: rock fall, ice fall, snow avalanche,
debris flow (rock_aval_clean groups; noise windows and Nisqually 2011 left out), icequake (REDPy), summit LF (PNSN).
Optional infrasound (2020+): 'heard' = peak rule (>= 3 coherent sites) AND >= 1 array F-stat detection from the source
direction (infra_fstat sites), from the 4 Dec runs; events without infrasound get NaN and are scored without it.
Questions (held-out: leave one group out, group = class | day, REDPy family for icequakes; logistic, balanced):
  falls (rock + ice) vs flows (avalanche + debris), rock vs ice fall, rock vs avalanche, mass movements vs quake-like,
  icequake vs summit LF; feature sets: durations only, + spectral, all; raw vs reduced; single-feature AUCs.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/physics_classify.py
Out: W/physics_lab/classify.json
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.metrics import roc_auc_score

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
W = P.W; O = os.path.join(W, "physics_lab"); NB = 1000
SETS = {"durations": ["dur_q_24", "dur_e_bb", "rise_bb"],
        "spectral": ["hf_48_24", "hf_816_24", "lf_12_24", "evo_816_24"]}
SETS["all"] = SETS["durations"] + SETS["spectral"]
TASKS = {"fall vs flow": (["rockfall", "ice fall"], ["snow avalanche", "debris flow"]),
         "rock vs ice fall": (["rockfall"], ["ice fall"]),
         "rock vs avalanche": (["rockfall"], ["snow avalanche"]),
         "mass movement vs quake-like": (["rockfall", "ice fall", "snow avalanche", "debris flow"], ["icequake", "summit LF"]),
         "icequake vs summit LF": (["icequake"], ["summit LF"])}


def heard():
    out = {}
    try:
        sys.path.insert(0, os.path.join(HERE, "..", "subtype")); import qs_check as QC
        F = "/data/wsd01/ak287/subtype/infra_scan/fstat"; E = pd.read_csv(f"{F}/events.csv"); S = pd.read_parquet(f"{F}/sites.parquet")
        R = QC.ref_arrivals()[0]; pk = QC.fires(R[R.id.isin(E.id)].drop(columns="cls"), 0.0)
        g = S.groupby("id"); fk = (g.det_0.sum() >= 1) & (g.size() >= 3)
        ids = E[E.kind == "ref"].id
        out = (pk.reindex(ids).fillna(False) & fk.reindex(ids).fillna(False)).astype(float).to_dict()
    except Exception as ex:
        print("no infrasound:", ex)
    return out


def boot(y, s, g, rng):
    ug = np.unique(g); idx = {k: np.where(g == k)[0] for k in ug}; o = []
    for _ in range(NB):
        j = np.concatenate([idx[k] for k in rng.choice(ug, len(ug))])
        if len(np.unique(y[j])) == 2:
            o.append(roc_auc_score(y[j], s[j]))
    return [round(float(np.percentile(o, q)), 3) for q in (2.5, 97.5)]


def held_out(X, y, g):
    s = np.full(len(y), np.nan)
    for k in np.unique(g):
        m = g == k
        if len(np.unique(y[~m])) < 2:
            continue
        mdl = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000))
        s[m] = mdl.fit(X[~m], y[~m]).predict_proba(X[m])[:, 1]
    return s


def main():
    V = pd.read_parquet(os.path.join(O, "events.parquet"))
    V = V[V.group.isin(["rockfall", "ice fall", "snow avalanche", "debris flow", "icequake", "summit LF"])].copy()
    T = pd.read_csv(os.path.join(W, "env_store", "events.csv"), usecols=["id", "t0"]); V = V.merge(T, on="id", how="left")
    V["grp"] = np.where(V.group == "icequake", "fam" + V.id.str.extract(r"redpy(\d+)_")[0].fillna(""),
                        V.group + "|" + pd.to_datetime(V.t0, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d"))
    H = heard(); V["heard"] = V.id.map(H)
    rng = np.random.default_rng(0); res = dict(n=V.group.value_counts().to_dict(), heard_by_class=V.groupby("group").heard.agg(["count", "mean"]).round(2).to_dict())
    print(res["n"], res["heard_by_class"], flush=True)
    for task, (A, B) in TASKS.items():
        D = V[V.group.isin(A + B)].reset_index(drop=True); y = D.group.isin(B).astype(int).values; g = D.grp.values
        r = dict(n_a=int((y == 0).sum()), n_b=int(y.sum()), sets={}, single={})
        for sname, cols in SETS.items():
            for red in (False, True):
                c = [x + "_r" for x in cols] if red else cols
                s = held_out(D[c].values, y, g); ok = np.isfinite(s)
                r["sets"][f"{sname}{'_reduced' if red else ''}"] = dict(auc=round(float(roc_auc_score(y[ok], s[ok])), 3), ci=boot(y[ok], s[ok], g[ok], rng))
            if task in ("fall vs flow", "rock vs avalanche") and sname == "all":
                Dh = D.assign(heard=D.heard)
                c = [x + "_r" for x in cols] + ["heard"]; m = Dh.heard.notna().values
                if m.sum() >= 10 and len(np.unique(y[m])) == 2:
                    s = held_out(Dh.loc[m, c].values, y[m], g[m]); ok = np.isfinite(s)
                    r["sets"]["all_reduced+infrasound (2020+)"] = dict(n=int(m.sum()), auc=round(float(roc_auc_score(y[m][ok], s[ok])), 3), ci=boot(y[m][ok], s[ok], g[m][ok], rng))
        for f in SETS["all"]:
            for col in (f, f + "_r"):
                q = D[col].values; ok = np.isfinite(q)
                if ok.sum() >= 10 and len(np.unique(y[ok])) == 2:
                    u = roc_auc_score(y[ok], q[ok]); r["single"][col] = round(float(max(u, 1 - u)), 3)
        r["single"] = dict(sorted(r["single"].items(), key=lambda kv: -kv[1])[:6])
        res[task] = r
        print(task, json.dumps(r), flush=True)
    med = V.groupby("group")[[x + "_r" for x in SETS["all"]] + ["snr_db", "n_sta"]].median().round(2)
    res["medians_reduced"] = med.to_dict(orient="index"); print(med.to_string(), flush=True)
    json.dump(res, open(os.path.join(O, "classify.json"), "w"), indent=1)
    print("CLS_DONE", flush=True)


if __name__ == "__main__":
    main()
