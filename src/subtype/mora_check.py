"""Blind test of the frozen typing model on timed Mount Rainier events from the NPS geologic event database
(morageology.com/geoEvent.php, S. Beason). None of these were used to train the model.

Window start: the largest catalog event within tol_min of the reported time (reported times are rounded), else the
reported time. Same fetch, features and 6-class long + multi model as apply.py.

  ~/miniconda3/envs/surface/bin/python src/subtype/mora_check.py windows|fetch|features|predict
In:  W/mora/events_timed.csv (hand-transcribed from the database pages, UTC)
Out: W/mora/windows.csv, W/mora_multi/, W/mora/features.csv, data/subtype/mora_pred.csv, mora_check.txt
"""
import os, sys, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F
import apply as A

D = os.path.join(F.W, "mora")
A.SUB = "mora_multi"
A.IN_CSV, A.FEAT_CSV = "mora/windows.csv", "mora/features.csv"


def windows():
    E = pd.read_csv(os.path.join(D, "events_timed.csv"))
    E["t"] = pd.to_datetime(E.t_rep, utc=True, format="ISO8601")
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "label", "M"])
    rows = []
    for r in E.itertuples():
        tol = pd.Timedelta(minutes=r.tol_min)
        w = C[(C.t_onset >= r.t - tol) & (C.t_onset <= r.t + tol) & C.M.notna()]
        b = w.loc[w.M.idxmax()] if len(w) else None
        t0 = b.t_onset if b is not None else r.t
        rows.append(dict(id=r.id, cls=r.cls, t0=t0, t1=t0, lat=r.lat, lon=r.lon, volcano="Rainier", t_rep=r.t,
                         cat_id=b.id if b is not None else "", cat_label=b.label if b is not None else "",
                         cat_M=b.M if b is not None else np.nan, note=r.note))
    pd.DataFrame(rows).to_csv(os.path.join(D, "windows.csv"), index=False)
    print(pd.DataFrame(rows)[["id", "cls", "t_rep", "t0", "cat_label", "cat_M"]].to_string())


def predict():
    from sklearn.ensemble import RandomForestClassifier
    COLS = F.LONG_FEATURES + F.MULTI_FEATURES
    T = pd.read_csv(os.path.join(F.W, "features_long.csv")).merge(pd.read_csv(os.path.join(F.W, "features_multi.csv")), on="id")
    T = T.merge(pd.read_csv(os.path.join(F.W, "refs.csv"))[["id", "cls"]], on="id")
    X = pd.read_csv(os.path.join(D, "features.csv")).merge(pd.read_csv(os.path.join(D, "windows.csv")), on="id")
    med = T[COLS].median()
    m = RandomForestClassifier(n_estimators=600, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=16)
    m.fit(T[COLS].fillna(med), T.cls)
    P = m.predict_proba(X[COLS].fillna(med))
    X["pred"] = m.classes_[P.argmax(1)]
    X["p_pred"] = P.max(1).round(2)
    for c, k in zip(m.classes_, P.T):
        X["p_" + c.replace(" ", "_")] = k.round(2)
    mass = {"rockfall", "snow avalanche", "ice fall"}
    X["group"] = np.where(X.cls == "debris flow", "debris flow", "rock/ice/snow")
    X["pred_group"] = np.where(X.pred == "debris flow", "debris flow", np.where(X.pred.isin(mass), "rock/ice/snow", "not mass movement"))
    X.to_csv(os.path.join(F.REPO, "data", "subtype", "mora_pred.csv"), index=False)
    pcols = [c for c in X.columns if c.startswith("p_") and c != "p_pred"]
    L = [f"{len(X)} timed NPS events, frozen 6-class model (long + multi)",
         X[["id", "cls", "t0", "cat_label", "clean_db", "pred", "p_pred"] + pcols].to_string(index=False),
         "\nexact class:", pd.crosstab(X.cls, X.pred).to_string(),
         "\ngroup:", pd.crosstab(X.group, X.pred_group).to_string()]
    open(os.path.join(F.REPO, "data", "subtype", "mora_check.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["windows", "fetch", "features", "predict"])
    s = ap.parse_args().step
    {"windows": windows, "predict": predict, "fetch": lambda: A.fetch(), "features": lambda: A.features()}[s]()
