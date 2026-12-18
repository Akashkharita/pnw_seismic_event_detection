"""Type the biggest unlabelled Rainier surface events with the feasibility model, for outside checks (ledger C73 next).

Candidates: catalog su within CAND_KM of the Rainier summit, located, the N_CAND largest by magnitude with M <= M_MAX
(larger "su" are regional earthquakes or glitches), none within an hour of a reference event. Waveforms and features
exactly as the references (feasibility.fetch_one on the 12-minute window at up to 8 stations; long features from the
3 best stations, multi-station features from all; feasibility.degrade with no target, same code as the noise test).
Model: random forest on long + multi-station features, trained on all reference events (6 classes); no season or hour,
so the season of each predicted type is an independent check.

  ~/miniconda3/envs/surface/bin/python src/subtype/apply.py cands|fetch|features|predict
Out: W/cands.csv, W/cand_multi/, W/features_cands.csv, data/subtype/cands_pred.csv, cands_check.txt
"""
import os, sys, json, argparse
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F

N_CAND, CAND_KM, M_MAX = 500, 10.0, 3.0
SUB = "cand_multi"
IN_CSV, FEAT_CSV = "cands.csv", "features_cands.csv"   # mora_check.py reuses fetch/features with its own files


def cands():
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_onset", "label", "M", "d_summit_km", "lat", "lon", "n_sta", "pnsn_type"])
    C = C[(C.label == "su") & (C.d_summit_km <= CAND_KM) & C.lat.notna() & (C.M <= M_MAX)].copy()
    R = pd.read_csv(os.path.join(F.W, "refs.csv"))
    rt = np.sort(pd.to_datetime(R.t0, utc=True, format="ISO8601").astype("int64").to_numpy() / 1e9)
    t = C.t_onset.astype("int64").to_numpy() / 1e9
    i = np.clip(np.searchsorted(rt, t), 1, len(rt) - 1)
    C = C[np.minimum(abs(t - rt[i - 1]), abs(t - rt[i])) > 3600]
    C = C.nlargest(N_CAND, "M")
    out = pd.DataFrame(dict(id=C.id, t0=C.t_onset, t1=C.t_onset, lat=C.lat, lon=C.lon, M=C.M, n_sta=C.n_sta,
                            pnsn_type=C.pnsn_type, d_summit_km=C.d_summit_km, volcano="Rainier"))
    out.to_csv(os.path.join(F.W, "cands.csv"), index=False)
    print(len(out), "candidates, M", round(out.M.min(), 2), "to", round(out.M.max(), 2))


def _one(r):
    try:
        return F.fetch_one(r, S_, SUB)
    except Exception as ex:
        return "error " + repr(ex)[:120]


def _init(sem, S):
    global S_
    S_ = S
    F.init_worker(sem)


def fetch(procs=8):
    os.makedirs(os.path.join(F.W, SUB), exist_ok=True)
    R = pd.read_csv(os.path.join(F.W, IN_CSV))
    todo = [r for r in R.to_dict("records") if not os.path.exists(os.path.join(F.W, SUB, f"{r['id']}.npz"))]
    print(len(todo), "to fetch", flush=True)
    err = 0
    with Pool(procs, _init, (Semaphore(4), F.stations())) as pool:
        for i, s in enumerate(pool.imap_unordered(_one, todo, chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 50 == 0:
                print(f"fetched {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


def features():
    R = pd.read_csv(os.path.join(F.W, IN_CSV))
    rows = []
    for r in R.to_dict("records"):
        p = os.path.join(F.W, SUB, f"{r['id']}.npz")
        if not os.path.exists(p):
            continue
        z = np.load(p, allow_pickle=True)
        nz = {"data": [np.zeros(1)] * len(z["data"])}           # no added noise: every station kept
        d, ev_db, snr = F.degrade(z, nz, None, None)
        if d is None:
            continue
        best = np.argsort(snr)[-3:]
        L = [f for f in (F.long_features(d["data"][i], d["fs"][i]) for i in best) if np.isfinite(f["L_dur_noise_s"])]
        rows.append(dict(id=r["id"], clean_db=round(float(ev_db), 1), n_long=len(L),
                         **(pd.DataFrame(L).median().to_dict() if L else {}), **F.multi_features(d, F.VOLC["Rainier"])))
    pd.DataFrame(rows).to_csv(os.path.join(F.W, FEAT_CSV), index=False)
    print(len(rows), "candidates with features")


def predict():
    from sklearn.ensemble import RandomForestClassifier
    COLS = F.LONG_FEATURES + F.MULTI_FEATURES
    T = pd.read_csv(os.path.join(F.W, "features_long.csv")).merge(pd.read_csv(os.path.join(F.W, "features_multi.csv")), on="id")
    T = T.merge(pd.read_csv(os.path.join(F.W, "refs.csv"))[["id", "cls"]], on="id")
    X = pd.read_csv(os.path.join(F.W, "features_cands.csv")).merge(pd.read_csv(os.path.join(F.W, "cands.csv")), on="id")
    med = T[COLS].median()
    m = RandomForestClassifier(n_estimators=600, class_weight="balanced", min_samples_leaf=2, random_state=0, n_jobs=16)
    m.fit(T[COLS].fillna(med), T.cls)
    P = m.predict_proba(X[COLS].fillna(med))
    X["pred"] = m.classes_[P.argmax(1)]
    X["p_pred"] = P.max(1).round(2)
    for c, k in zip(m.classes_, P.T):
        X["p_" + c.replace(" ", "_")] = k.round(3)
    t = pd.to_datetime(X.t0, utc=True, format="ISO8601").dt.tz_convert("US/Pacific")
    X["month"] = t.dt.month
    X.to_csv(os.path.join(F.REPO, "data", "subtype", "cands_pred.csv"), index=False)
    L = [f"{len(X)} candidates (biggest Rainier su, M {X.M.min():.2f}-{X.M.max():.2f}), predicted type (6-class, long + multi)",
         X.pred.value_counts().to_string(), "\nmonth of each predicted type (independent: no season feature in the model)",
         pd.crosstab(X.pred, X.month).to_string(),
         "\nconfident (p >= 0.6): " + X[X.p_pred >= 0.6].pred.value_counts().to_dict().__repr__()]
    open(os.path.join(F.REPO, "data", "subtype", "cands_check.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["cands", "fetch", "features", "predict"])
    dict(cands=cands, fetch=fetch, features=features, predict=predict)[ap.parse_args().step]()
