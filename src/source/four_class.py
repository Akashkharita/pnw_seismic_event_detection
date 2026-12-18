"""Four-class test on the references: icequake, summit LF, fall (rock + ice), snow avalanche (7 Dec 2026).

Question: given an su's seismic features, infrasound and location, how surely can we name it?
Criteria written before running (pre-registered):
  CLEAR    every class held-out recall >= 0.80, macro one-vs-rest AUC >= 0.90, and fall and avalanche recall each at
           least 0.15 above the season-only baseline
  PARTIAL  macro AUC >= 0.80 but some class recall < 0.80
  NOT      otherwise
Data: physics_lab events (7 station-corrected features, durations as log10), audit/esec_nps/infra_events.csv
(wide-window infrasound: share of arrays hearing the event from the source direction, the same share in the pre-event
noise, best F / threshold, longest coherent run), env_store events (location, time, label source).
Model: multinomial logistic regression (standardised, class-balanced, C = 0.5); held out by episode (icequakes: REDPy
family; others: class + day). Variants:
  seismic_all      seismic features, every reference with features
  seismic_sub      seismic features, only references that also have infrasound (fair comparison)
  seis_infra       seismic + infrasound
  seis_infra_loc   + elevation and distance from the summit (summit LF are defined by location, flow-log events
                   were placed on the summit: read as an upper bound, not a result)
  infra_only       infrasound features only
  season_only      winter flag only (the confound)
  seis_infra_curated  seis_infra with falls and avalanches from ESEC + NPS only
Outputs per variant: row-normalised confusion matrix, per-class recall (episode bootstrap 95% CI) and precision,
macro AUC, share of events with top probability >= 0.8 and their accuracy; permutation null (200) of balanced
accuracy for seis_infra; verdict against the criteria.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/four_class.py
Out: W/audit/four_class/{result.json, predictions.csv}
"""
import os, json, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score, confusion_matrix
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/four_class"
FE = ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "hf_48_24_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
INF = ["frac", "frac_noise", "lbest_F", "lbest_s"]; LOC = ["elev_km", "d_summit_km"]
CL = ["icequake", "summit LF", "fall", "avalanche"]
MAP = {"icequake": "icequake", "summit LF": "summit LF", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche"}
SUMMIT = (46.8528, -121.7603)


def load():
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet"); R = R[R.group.isin(MAP)].dropna(subset=FE).copy()
    E = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "lat", "lon", "elev", "t0", "source"])
    I = pd.read_csv(f"{W}/audit/esec_nps/infra_events.csv")
    R = R.merge(E, on="id", how="left").merge(I[["id", "frac", "frac_noise", "best_F", "best_s"]], on="id", how="left")
    for c in FE[:3]:
        R[c] = np.log10(R[c].clip(lower=0.5))
    R["lbest_F"] = np.log1p(R.best_F); R["lbest_s"] = np.log1p(R.best_s)
    R["elev_km"] = R.elev / 1000.0
    k = 111.32 * np.cos(np.radians(46.85)); R["d_summit_km"] = np.hypot((R.lat - SUMMIT[0]) * 110.57, (R.lon - SUMMIT[1]) * k)
    t = pd.to_datetime(R.t0, utc=True, format="ISO8601"); R["winter"] = t.dt.month.isin([11, 12, 1, 2, 3, 4]).astype(float)
    R["cls"] = R.group.map(MAP)
    fam = R.id.str.extract(r"redpy(\d+)_")[0]
    R["ep"] = np.where(R.cls == "icequake", "fam" + fam.fillna(""), R.cls + "|" + t.dt.strftime("%Y-%m-%d"))
    return R.reset_index(drop=True)


def heldout(D, cols):
    y = D.cls.values; g = D.ep.values; P = np.full((len(D), len(CL)), np.nan)
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000))
    for e in np.unique(g):
        m = g == e
        tr = ~m
        if set(y[tr]) != set(CL):
            continue
        X = D.loc[tr, cols].fillna(D.loc[tr, cols].median()).values; Xt = D.loc[m, cols].fillna(D.loc[tr, cols].median()).values
        mod = mk().fit(X, y[tr]); pr = mod.predict_proba(Xt); order = [list(mod.classes_).index(c) for c in CL]
        P[m] = pr[:, order]
    return P


def score(D, P, rng, boot=True):
    ok = ~np.isnan(P).any(1); y = D.cls.values[ok]; P = P[ok]; pred = np.array(CL)[P.argmax(1)]; g = D.ep.values[ok]
    cm = confusion_matrix(y, pred, labels=CL); cmn = cm / cm.sum(1, keepdims=True)
    rec = {c: round(float(cmn[i, i]), 3) for i, c in enumerate(CL)}
    prec = {c: round(float(cm[i, i] / cm[:, i].sum()), 3) if cm[:, i].sum() else None for i, c in enumerate(CL)}
    auc = {c: round(float(roc_auc_score(y == c, P[:, i])), 3) for i, c in enumerate(CL)}
    conf = P.max(1) >= 0.8
    out = dict(n={c: int((y == c).sum()) for c in CL}, recall=rec, precision=prec, auc_ovr=auc, macro_auc=round(float(np.mean(list(auc.values()))), 3),
               balanced_acc=round(float(np.mean(list(rec.values()))), 3), confusion=pd.DataFrame(cmn, index=CL, columns=CL).round(2).to_dict(orient="index"),
               confident_share=round(float(conf.mean()), 3), confident_acc=round(float((pred[conf] == y[conf]).mean()), 3) if conf.any() else None)
    if boot:
        eps = np.unique(g); idx = {e: np.where(g == e)[0] for e in eps}; B = {c: [] for c in CL}
        for _ in range(500):
            j = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))])
            for c in CL:
                m = y[j] == c
                if m.any():
                    B[c].append(float((pred[j][m] == c).mean()))
        out["recall_ci"] = {c: [round(float(np.percentile(B[c], 2.5)), 3), round(float(np.percentile(B[c], 97.5)), 3)] for c in CL}
    return out, pred, ok


def verdict(v, base):
    r = v["recall"]
    if all(r[c] >= 0.8 for c in CL) and v["macro_auc"] >= 0.9 and r["fall"] - base["recall"]["fall"] >= 0.15 and r["avalanche"] - base["recall"]["avalanche"] >= 0.15:
        return "CLEAR"
    return "PARTIAL" if v["macro_auc"] >= 0.8 else "NOT"


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(0)
    R = load(); Ri = R.dropna(subset=["frac"]).reset_index(drop=True)
    Rc = Ri[~(Ri.cls.isin(["fall", "avalanche"]) & ~Ri.source.isin(["ESEC", "NPS"]))].reset_index(drop=True)
    V = {"seismic_all": (R, FE), "seismic_sub": (Ri, FE), "seis_infra": (Ri, FE + INF), "seis_infra_loc": (Ri, FE + INF + LOC),
         "infra_only": (Ri, INF), "season_only": (Ri, ["winter"]), "seismic_all_season_only": (R, ["winter"]), "seis_infra_curated": (Rc, FE + INF)}
    res = {}; preds = []
    for nm, (D, cols) in V.items():
        P = heldout(D, cols); s, pred, ok = score(D, P, rng); res[nm] = s
        preds.append(pd.DataFrame(dict(variant=nm, id=D.id.values[ok], cls=D.cls.values[ok], pred=pred)))
        print(nm, "n", s["n"], "recall", s["recall"], "ci", s.get("recall_ci"), "macroAUC", s["macro_auc"], "conf", s["confident_share"], s["confident_acc"], flush=True)
    for nm, base in (("seismic_all", "seismic_all_season_only"), ("seismic_sub", "season_only"), ("seis_infra", "season_only"),
                     ("seis_infra_loc", "season_only"), ("infra_only", "season_only"), ("seis_infra_curated", "season_only")):
        res[nm]["verdict"] = verdict(res[nm], res[base])
    D = Ri; y0 = D.cls.values.copy(); null = []
    for i in range(200):
        Dp = D.copy(); Dp["cls"] = rng.permutation(y0); s, _, _ = score(Dp, heldout(Dp, FE + INF), rng, boot=False); null.append(s["balanced_acc"])
    res["seis_infra"]["perm_balanced_acc_95"] = round(float(np.percentile(null, 95)), 3)
    res["seis_infra"]["perm_p"] = round(float((np.array(null) >= res["seis_infra"]["balanced_acc"]).mean()), 4)
    for nm in res:
        print(nm, "verdict", res[nm].get("verdict"), "confusion", json.dumps(res[nm]["confusion"]), flush=True)
    print("perm", res["seis_infra"]["perm_balanced_acc_95"], res["seis_infra"]["perm_p"], flush=True)
    pd.concat(preds).to_csv(f"{O}/predictions.csv", index=False)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1); print("FOUR_DONE", flush=True)


if __name__ == "__main__":
    main()
