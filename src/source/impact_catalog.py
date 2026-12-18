"""High-frequency impact signals in the catalog su (2 Dec 2026). physics_features.py hf: the 20-45 Hz impact rate at the
nearest stations separates the reference rockfalls from snow avalanches (AUC 0.80, 0.85 when the 20-45 Hz SNR >= 15 dB)
while 5-20 Hz does not. How many catalog su carry that signal, are they heard on infrasound, and where are they?

  feats    physics_features._hf_event (5-20 and 20-45 Hz, nearest 3 stations at 100 Hz with 2-8 Hz SNR >= 15 dB) on the
           su of the clustering sample (cluster_v3 sample.csv, 8-station 12-min windows cluster_v3/wave_multi), from the
           catalog location (catalog_columns.parquet) when loc_ok, else the window centre (lat_win, lon_win)
  tiers    hf_ok   = nearest station 20-45 Hz SNR >= HF_SNR dB (the impact rate can be measured)
           impact  = hf_ok and 20-45 Hz impact rate (median of the 3 stations) >= RATE_MIN per 10 s; RATE_MIN from the
                     references (the rate that best splits rockfall from snow avalanche with HF_SNR met, Youden)
  infra    on the 2020+ overlap with the infrasound scan (subtype/infra_scan/direct/events.parquet): share heard (fires)
           impact vs other hf_ok su, raw, by detectability (sens bins) and in a logistic fires ~ impact + sens + M + s_db
  where    sector, distance from the summit, surface elevation, nearest-station distance, M of impact vs other hf_ok su
           (loc_ok only), and per-sector impact share against the share expected from a logistic on the recording
           (nearest distance, M, snr3, 20-45 Hz SNR) -> excess that the station geometry does not explain
  PS_OUT=/data/wsd01/ak287/source/epoch OMP_NUM_THREADS=1 ~/miniconda3/envs/surface/bin/python src/source/impact_catalog.py feats|test
Out: /data/wsd01/ak287/source/epoch/physics/ (impact_catalog.parquet, impact_catalog.json)
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import physics_features as PF                                   # noqa: E402

CL = "/data/wsd01/ak287/cluster_v3"
INFRA = "/data/wsd01/ak287/subtype/infra_scan/direct/events.parquet"
OUT = os.path.join(PF.O, "impact_catalog.parquet")
HF_SNR, SEED = 15.0, 0
T = "20_45"


def feats():
    S = pd.read_csv(os.path.join(CL, "sample.csv")); S = S[S.label == "su"]
    C = pd.read_parquet(os.path.join(PF.P.W, "catalog_columns.parquet"), columns=["id", "lat", "lon", "loc_ok"])
    S = S.drop(columns=["lat", "lon"]).merge(C, on="id", how="left")
    ok = S.loc_ok.fillna(False).astype(bool)
    S["la"], S["lo"] = np.where(ok, S.lat, S.lat_win), np.where(ok, S.lon, S.lon_win)
    PF.HF_WAVE = os.path.join(CL, "wave_multi"); PF.HF_BANDS = [(5, 20), (20, 45)]
    with Pool(32) as p:
        X = pd.DataFrame([x for x in p.map(PF._hf_event, list(zip(S.id, S.la, S.lo)), chunksize=20) if x is not None])
    for b in PF.HF_BANDS:
        for c in PF.IMP + ["snr"]:
            X[f"{c}_{b[0]}_{b[1]}"] = X[[f"{c}_{b[0]}_{b[1]}_n{j}" for j in (1, 2, 3) if f"{c}_{b[0]}_{b[1]}_n{j}" in X]].median(1)
    X.to_parquet(OUT, index=False)
    print(len(S), "su;", len(X), "with a 100-Hz station at SNR >= 15 dB", flush=True)


def _threshold():
    """Youden rate on the references with the nearest 20-45 Hz SNR >= HF_SNR; returns rate, TPR, FPR, n."""
    R = pd.read_parquet(os.path.join(PF.O, "hf_feats.parquet"))
    R = R[R.cls.isin(["rockfall", "snow avalanche"]) & (R[f"snr_{T}_n1"] >= HF_SNR)]
    y, x = (R.cls == "rockfall").to_numpy(), R[f"imp_rate_{T}"].to_numpy()
    best = max(((x[y] >= t).mean() - (x[~y] >= t).mean(), t) for t in np.unique(x[np.isfinite(x)]))[1]
    out = dict(rate_min=float(best), tpr=round(float((x[y] >= best).mean()), 2), fpr=round(float((x[~y] >= best).mean()), 2), n_rock=int(y.sum()), n_aval=int((~y).sum()))
    I = pd.read_parquet(os.path.join(PF.O, "hf_feats.parquet")); I = I[(I.cls == "ice fall") & (I[f"snr_{T}_n1"] >= HF_SNR)]
    out["ice_fall_pass"] = f"{int((I[f'imp_rate_{T}'] >= best).sum())}/{len(I)}"
    return out


def test():
    import statsmodels.formula.api as smf
    th = _threshold(); print("threshold", th, flush=True)
    X = pd.read_parquet(OUT)
    S = pd.read_csv(os.path.join(CL, "sample.csv"), usecols=["id", "label", "year"]); S = S[S.label == "su"]
    C = pd.read_parquet(os.path.join(PF.P.W, "catalog_columns.parquet"),
                        columns=["id", "M", "snr3", "loc_ok", "d_summit_km", "sector", "surf_elev_km", "lat", "lon"])
    D = S.merge(X, on="id", how="left").merge(C, on="id", how="left")
    D["hf_ok"] = D[f"snr_{T}_n1"] >= HF_SNR
    D["impact"] = D.hf_ok & (D[f"imp_rate_{T}"] >= th["rate_min"])
    res = dict(threshold=th, n_su=len(D), n_measured=int(D[f"snr_{T}_n1"].notna().sum()), n_hf_ok=int(D.hf_ok.sum()), n_impact=int(D.impact.sum()))
    res["share_impact_all"] = round(D.impact.mean(), 4); res["share_impact_of_hf_ok"] = round(D[D.hf_ok].impact.mean(), 3)
    res["by_year"] = D.groupby("year").agg(n=("id", "size"), hf_ok=("hf_ok", "mean"), impact=("impact", "mean")).round(3).reset_index().to_dict("records")
    H = D[D.hf_ok].copy()
    res["M_median"] = H.groupby("impact").M.median().round(2).to_dict()
    # infrasound
    I = pd.read_parquet(INFRA, columns=["id", "fires", "sens", "s_db"])
    J = H.merge(I, on="id"); J["fires"] = J.fires.astype(int); J["imp"] = J.impact.astype(int)
    res["infra"] = dict(n=len(J), n_impact=int(J.imp.sum()),
                        heard=J.groupby("impact").fires.mean().round(3).to_dict(),
                        by_sens=J.assign(sb=pd.cut(J.sens, [0, 0.25, 0.5, 1.01])).groupby(["sb", "impact"], observed=True).fires.agg(["mean", "size"]).round(3).reset_index().astype(str).to_dict("records"))
    try:
        m = smf.logit("fires ~ imp + sens + M + s_db", J.dropna(subset=["M", "sens", "s_db"])).fit(disp=0)
        res["infra"]["logit_imp"] = dict(OR=round(float(np.exp(m.params["imp"])), 2), ci=np.round(np.exp(m.conf_int().loc["imp"]), 2).tolist(), p=float(m.pvalues["imp"]))
    except Exception as e:
        res["infra"]["logit_imp"] = str(e)
    # where
    L = H[H.loc_ok.fillna(False).astype(bool)].copy(); L["imp"] = L.impact.astype(int); L["R1"] = L.R_n1
    res["where"] = dict(n=len(L), n_impact=int(L.imp.sum()),
                        medians={c: L.groupby("impact")[c].median().round(2).to_dict() for c in ["d_summit_km", "surf_elev_km", "R1", "M", "snr3"]})
    m = smf.logit("imp ~ np.log(R1) + M + snr3 + Q('snr_20_45_n1')", L.dropna(subset=["R1", "M", "snr3"])).fit(disp=0)
    L.loc[m.fittedvalues.index, "p_exp"] = m.fittedvalues.pipe(lambda z: 1 / (1 + np.exp(-z)))
    g = L.dropna(subset=["p_exp"]).groupby("sector").agg(n=("imp", "size"), obs=("imp", "mean"), exp=("p_exp", "mean"))
    g["ratio"] = g.obs / g.exp
    rng = np.random.default_rng(SEED); Lp = L.dropna(subset=["p_exp"])
    sims = np.array([Lp.assign(s=rng.random(len(Lp)) < Lp.p_exp).groupby("sector").s.mean().reindex(g.index).to_numpy() for _ in range(1000)])
    g["p_hi"] = (sims >= g.obs.to_numpy()).mean(0); g["p_lo"] = (sims <= g.obs.to_numpy()).mean(0)
    res["where"]["sector"] = g.round(3).reset_index().to_dict("records")
    L["db"] = pd.cut(L.d_summit_km, [0, 2, 4, 6, 10, 30])
    res["where"]["by_dsummit"] = L.groupby("db", observed=True).agg(n=("imp", "size"), obs=("imp", "mean"), exp=("p_exp", "mean")).round(3).reset_index().astype(str).to_dict("records")
    L["eb"] = pd.cut(L.surf_elev_km, [0, 2, 2.5, 3, 3.5, 5])
    res["where"]["by_elev"] = L.groupby("eb", observed=True).agg(n=("imp", "size"), obs=("imp", "mean"), exp=("p_exp", "mean")).round(3).reset_index().astype(str).to_dict("records")
    D[["id", "year", "lat", "lon", "loc_ok", "M", "hf_ok", "impact", f"imp_rate_{T}", f"snr_{T}_n1", "R_n1"]].to_parquet(os.path.join(PF.O, "impact_catalog_tiers.parquet"), index=False)
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    json.dump(res, open(os.path.join(PF.O, "impact_catalog.json"), "w"), indent=1, default=str)
    print("ALL_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["feats", "test"]); a = ap.parse_args()
    dict(feats=feats, test=test)[a.step]()
