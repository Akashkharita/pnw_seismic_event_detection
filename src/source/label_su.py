"""Label the sampled su with the two-step model and look for season / location / year patterns (7 Dec 2026).

Step 1  quake (icequake + summit LF) vs mass movement: logistic on log rise time + log energy duration (corrected), trained
        on all references; held-out scores give the threshold where 'mass movement' precision reaches 0.8 on the reference
        mix (THR_MM); 'quake-like' below 0.2; else uncertain. Applied to the 33,371 physics-catalog su.
Step 2  fall vs avalanche, only for step-1 mass movements with 3-component data and SNR >= 35 dB: logistic on PhaseNet
        P probability (instance, stead) + log duration + log rise time, trained on rock / ice falls vs snow avalanches;
        p >= 0.7 avalanche-like, <= 0.3 fall-like, else mass movement (type unknown). Season is never a feature.
Patterns per label: month share / all-su share, elevation and distance from the summit for well-located events only
(loc_ok and spread < 1.5 km), quadrant, magnitude, year share (station set changes: read with care).
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/label_su.py step1|step2|patterns
Out: W/audit/labels/{step1.parquet, step2.parquet, labels.parquet, result.json}
"""
import os, sys, json, argparse, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import precision_recall_curve
import four_class as FC
warnings.filterwarnings("ignore")
W = FC.W; O = f"{W}/audit/labels"; CAT = f"{W}/physics_catalog"
S1 = ["rise_bb_r", "dur_e_bb_r"]; S2 = ["p_max_instance", "p_max_stead", "dur_e_bb_r", "rise_bb_r"]


def logf(D, cols):
    X = D[cols].copy()
    for c in ("rise_bb_r", "dur_e_bb_r"):
        if c in X:
            X[c] = np.log10(X[c].clip(lower=0.5))
    return X.values


def mk():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=5000))


def step1():
    os.makedirs(O, exist_ok=True)
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet"); R = R[R.group.isin(list(FC.MAP))].dropna(subset=S1).copy()
    R["cls"] = R.group.map(FC.MAP); y = R.cls.isin(["fall", "avalanche"]).astype(int).values
    t = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "t0"]).set_index("id").t0.reindex(R.id).values
    fam = R.id.str.extract(r"redpy(\d+)_")[0]; ep = np.where(R.cls == "icequake", "fam" + fam.fillna(""), R.cls + "|" + pd.to_datetime(t, utc=True, format="ISO8601").strftime("%Y-%m-%d"))
    s = np.full(len(R), np.nan)
    for e in np.unique(ep):
        m = ep == e
        s[m] = mk().fit(logf(R[~m], S1), y[~m]).predict_proba(logf(R[m], S1))[:, 1]
    p, r, th = precision_recall_curve(y, s); idx = np.where(p[:-1] >= 0.8)[0]; thr = float(th[idx[np.argmax(r[idx])]])
    model = mk().fit(logf(R, S1), y)
    V = pd.read_parquet(f"{CAT}/events.parquet").dropna(subset=S1)
    V["p_mm"] = model.predict_proba(logf(V, S1))[:, 1]
    V["step1"] = np.where(V.p_mm >= thr, "mass movement", np.where(V.p_mm <= 0.2, "quake-like", "uncertain"))
    V.to_parquet(f"{O}/step1.parquet", index=False)
    out = dict(thr_mm=round(thr, 3), recall_at_thr=round(float(((s >= thr) & (y == 1)).sum() / y.sum()), 3), n=int(len(V)),
               shares=V.step1.value_counts(normalize=True).round(3).to_dict(), counts=V.step1.value_counts().to_dict(),
               n_mm_p05=int((V.p_mm >= 0.5).sum()))
    json.dump(out, open(f"{O}/step1.json", "w"), indent=1); print(json.dumps(out), flush=True)


def step2():
    R = FC.load(); P = pd.read_parquet(f"{W}/audit/impulse/pn3c_events.parquet")[["id", "snr_db", "p_max_instance", "p_max_stead"]].rename(columns={"snr_db": "snr3c"})
    for c in ("rise_bb_r", "dur_e_bb_r"):
        R[c] = 10 ** R[c]                                           # four_class.load stores log10 durations
    M = R[R.cls.isin(["fall", "avalanche"])].merge(P, on="id"); M = M[M.snr3c >= 35]
    y = (M.cls == "avalanche").astype(int).values; model = mk().fit(logf(M, S2), y)
    s = np.full(len(M), np.nan)
    for e in M.ep.unique():
        m = (M.ep == e).values
        if len(set(y[~m])) == 2:
            s[m] = mk().fit(logf(M[~m], S2), y[~m]).predict_proba(logf(M[m], S2))[:, 1]
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s); res = dict(n_fall=int((y == 0).sum()), n_aval=int(y.sum()), heldout_auc=round(float(roc_auc_score(y[ok], s[ok])), 3),
                                    heldout_fall_ok=round(float((s[ok][y[ok] == 0] <= 0.3).mean()), 3), heldout_aval_ok=round(float((s[ok][y[ok] == 1] >= 0.7).mean()), 3))
    S = pd.read_parquet(f"{O}/step1.parquet")
    Q = pd.concat([pd.read_parquet(f"{W}/audit/impulse/pn3c_events.parquet"), pd.read_parquet(f"{O}/pn3c_mm.parquet")])[["id", "snr_db", "p_max_instance", "p_max_stead"]].drop_duplicates("id").rename(columns={"snr_db": "snr3c"})
    X = S[S.step1 == "mass movement"].merge(Q, on="id", how="inner")
    X = X[X.snr3c >= 35].dropna(subset=S2)
    X["p_aval"] = model.predict_proba(logf(X, S2))[:, 1]
    X["step2"] = np.where(X.p_aval >= 0.7, "avalanche-like", np.where(X.p_aval <= 0.3, "fall-like", "mass movement (type ?)"))
    X[["id", "p_aval", "step2", "snr3c", "p_max_instance"]].to_parquet(f"{O}/step2.parquet", index=False)
    res.update(n_su=int(len(X)), shares=X.step2.value_counts().to_dict())
    json.dump(res, open(f"{O}/step2.json", "w"), indent=1); print(json.dumps(res), flush=True)


def step2w():
    """Step 2 with the onset P read from first arrival to peak (pn_wide.py, C109): the pn3c p_max window sat on mis-placed
    onsets. Features p_wide + log duration + log rise; same references, SNR cut (pn3c 3-comp SNR >= 35 dB) and thresholds.
    Old outputs kept as *_pmax.*"""
    from multiprocessing import Pool
    from sklearn.metrics import roc_auc_score
    import pn_wide
    S2w = ["p_wide", "dur_e_bb_r", "rise_bb_r"]; pm = f"{O}/pn_wide_mm.parquet"
    if not os.path.exists(pm):
        with Pool(16) as pool:
            pd.DataFrame([x for y in pool.map(pn_wide.one, open(f"{O}/mm_ids.txt").read().split(), chunksize=4) for x in y]).to_parquet(pm, index=False)
    med = lambda f: pd.read_parquet(f).query("snr_db >= 15").groupby("id").p_wide.median().reset_index()
    Pw = pd.concat([med(f"{W}/audit/su3d/pn_wide_stations.parquet"), med(pm)]).drop_duplicates("id")
    snr = pd.concat([pd.read_parquet(f"{W}/audit/impulse/pn3c_events.parquet"), pd.read_parquet(f"{O}/pn3c_mm.parquet")])[["id", "snr_db"]].drop_duplicates("id").rename(columns={"snr_db": "snr3c"})
    R = FC.load()
    for c in ("rise_bb_r", "dur_e_bb_r"):
        R[c] = 10 ** R[c]
    M = R[R.cls.isin(["fall", "avalanche"])].merge(Pw, on="id").merge(snr, on="id"); M = M[M.snr3c >= 35]
    y = (M.cls == "avalanche").astype(int).values; model = mk().fit(logf(M, S2w), y)
    s = np.full(len(M), np.nan)
    for e in M.ep.unique():
        m = (M.ep == e).values
        if len(set(y[~m])) == 2:
            s[m] = mk().fit(logf(M[~m], S2w), y[~m]).predict_proba(logf(M[m], S2w))[:, 1]
    ok = np.isfinite(s); res = dict(features=S2w, n_fall=int((y == 0).sum()), n_aval=int(y.sum()), heldout_auc=round(float(roc_auc_score(y[ok], s[ok])), 3),
                                    heldout_fall_ok=round(float((s[ok][y[ok] == 0] <= 0.3).mean()), 3), heldout_aval_ok=round(float((s[ok][y[ok] == 1] >= 0.7).mean()), 3),
                                    heldout_fall_called_aval=round(float((s[ok][y[ok] == 0] >= 0.7).mean()), 3), heldout_aval_called_fall=round(float((s[ok][y[ok] == 1] <= 0.3).mean()), 3),
                                    coef=dict(zip(S2w, np.round(model[-1].coef_[0], 3).tolist())))
    S = pd.read_parquet(f"{O}/step1.parquet")
    X = S[S.step1 == "mass movement"].merge(Pw, on="id").merge(snr, on="id")
    X = X[X.snr3c >= 35].dropna(subset=S2w)
    X["p_aval"] = model.predict_proba(logf(X, S2w))[:, 1]
    X["step2"] = np.where(X.p_aval >= 0.7, "avalanche-like", np.where(X.p_aval <= 0.3, "fall-like", "mass movement (type ?)"))
    X = X.rename(columns={"p_wide": "p_max_instance"})                 # column name kept for the gallery / patterns readers
    X[["id", "p_aval", "step2", "snr3c", "p_max_instance"]].to_parquet(f"{O}/step2.parquet", index=False)
    old = pd.read_parquet(f"{O}/step2_pmax.parquet")[["id", "step2"]].rename(columns={"step2": "old"}); Y = X.merge(old, on="id", how="left")
    res.update(n_su=int(len(X)), shares=X.step2.value_counts().to_dict(), vs_pmax=pd.crosstab(Y.old.fillna("not labelled"), Y.step2).to_dict(orient="index"))   # rows old, columns new
    json.dump(res, open(f"{O}/step2.json", "w"), indent=1); print(json.dumps(res), flush=True)


def patterns():
    S = pd.read_parquet(f"{O}/step1.parquet")
    if os.path.exists(f"{O}/step2.parquet"):
        S = S.merge(pd.read_parquet(f"{O}/step2.parquet")[["id", "step2"]], on="id", how="left")
    else:
        S["step2"] = np.nan
    C = pd.read_parquet(f"{W}/catalog_columns.parquet")
    keep = [c for c in ["id", "lat", "lon", "loc_ok", "loc_spread_km", "d_summit_km", "surf_elev_km"] if c in C.columns]
    S = S.drop(columns=[c for c in ("d_summit_km", "surf_elev_km") if c in S.columns]).merge(C[keep], on="id", how="left")
    S["label"] = np.where(S.step2.notna(), S.step2, S.step1)
    good = S.loc_ok.fillna(False).astype(bool) & (S.get("loc_spread_km", pd.Series(0, index=S.index)).fillna(9) < 1.5) if "loc_ok" in S else pd.Series(False, index=S.index)
    S["good_loc"] = good
    base_m = S.month.value_counts(normalize=True).sort_index()
    res = dict(n=S.label.value_counts().to_dict(), good_loc_n=S[S.good_loc].label.value_counts().to_dict())
    res["month_ratio"] = {l: (d.month.value_counts(normalize=True).reindex(range(1, 13)).fillna(0) / base_m).round(2).tolist() for l, d in S.groupby("label") if len(d) >= 30}
    res["winter_share"] = {l: round(float(d.month.isin([11, 12, 1, 2, 3, 4]).mean()), 3) for l, d in S.groupby("label")}
    G = S[S.good_loc]
    res["elev_km_median_goodloc"] = G.groupby("label").surf_elev_km.median().round(2).to_dict()
    res["d_summit_km_median_goodloc"] = G.groupby("label").d_summit_km.median().round(2).to_dict()
    if "lat" in G:
        az = np.degrees(np.arctan2((G.lon + 121.7603) * np.cos(np.radians(46.85)), G.lat - 46.8528)) % 360
        G = G.assign(quad=pd.cut(az, [0, 90, 180, 270, 360], labels=["NE", "SE", "SW", "NW"], include_lowest=True))
        res["quadrant_share_goodloc"] = pd.crosstab(G.label, G.quad, normalize="index").round(3).to_dict(orient="index")
        res["quadrant_all_goodloc"] = G.quad.value_counts(normalize=True).round(3).to_dict()
    res["M_median"] = S.groupby("label").M.median().round(2).to_dict()
    res["year_share"] = pd.crosstab(S.year, S.label, normalize="index").round(3).to_dict(orient="index")
    S.to_parquet(f"{O}/labels.parquet", index=False)
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print("PATTERNS_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["step1", "step2", "step2w", "patterns"]); a = ap.parse_args()
    {"step1": step1, "step2": step2, "step2w": step2w, "patterns": patterns}[a.step]()
