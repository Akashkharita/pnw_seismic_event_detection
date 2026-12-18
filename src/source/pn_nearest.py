"""Does the onset-sharpness difference survive without the far stations? (8 Dec 2026)

pn_wide.py gives PhaseNet P per station (first arrival -3 s ... peak +2 s); its event value is the median over up to three
3-component stations within 15 km (nearest median 2.8 km, farthest 7.6 km), so path and distance mix into it. Here, on the
same events (pn_wide_events.csv, original 3-comp SNR >= 35 dB):
  nearest    P at the nearest station with SNR >= 15 dB only
  corrected  P minus a station + distance term fitted on the su sample (p ~ station + log10 distance, OLS); event = median
  near5      median over stations within 5 km only (events with none dropped)
Per version: class medians, AUC fall > avalanche and quake > avalanche with bootstrap 95% CI (2000 resamples), the su P<0.1
share and histogram; plus the nearest-station distance per class (a distance confound check).
  ~/miniconda3/envs/surface/bin/python src/source/pn_nearest.py
Out: W/audit/su3d/pn_nearest.json
"""
import json
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/su3d"; I3 = f"{W}/full_net/wave3c"


def dist(ids):
    out = []
    for i in ids:
        for k, v in np.load(f"{I3}/{i}.npz", allow_pickle=True)["sites"][0].items():
            out.append(dict(id=i, sta=k, d_km=float(v["d_km"])))
    return pd.DataFrame(out)


def auc_ci(d, pos, neg, f, rng):
    x = d[d.c.isin([pos, neg])].dropna(subset=[f]); y = (x.c == pos).astype(int).values; v = x[f].values
    a = roc_auc_score(y, v); b = []
    for _ in range(2000):
        i = np.concatenate([rng.choice(np.where(y == 1)[0], (y == 1).sum()), rng.choice(np.where(y == 0)[0], (y == 0).sum())])
        b.append(roc_auc_score(y[i], v[i]))
    return [round(float(a), 3), round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3), int((y == 1).sum()), int((y == 0).sum())]


def main():
    E = pd.read_csv(f"{O}/pn_wide_events.csv")[["id", "c"]]
    S = pd.read_parquet(f"{O}/pn_wide_stations.parquet"); S = S[S.id.isin(E.id) & (S.snr_db >= 15)].dropna(subset=["p_wide"])
    S = S.merge(dist(E.id.unique()), on=["id", "sta"]).merge(E, on="id")
    S["ld"] = np.log10(S.d_km.clip(lower=0.5))
    su = S[S.c == "su sample"]; X = pd.get_dummies(su.sta, dtype=float); X["ld"] = su.ld
    beta, *_ = np.linalg.lstsq(np.column_stack([X.values]), su.p_wide.values, rcond=None); coef = dict(zip(X.columns, beta))
    S["p_corr"] = S.p_wide - S.sta.map(coef).fillna(np.nan) - coef["ld"] * S.ld + su.p_wide.mean()
    near = S.sort_values("d_km").groupby("id").first().reset_index()
    V = {"median_all": S.groupby("id").agg(p=("p_wide", "median"), c=("c", "first")).reset_index(),
         "nearest": near.rename(columns={"p_wide": "p"})[["id", "p", "c"]],
         "corrected": S.dropna(subset=["p_corr"]).groupby("id").agg(p=("p_corr", "median"), c=("c", "first")).reset_index(),
         "near5": S[S.d_km <= 5].groupby("id").agg(p=("p_wide", "median"), c=("c", "first")).reset_index()}
    rng = np.random.default_rng(0); res = dict(distance_coef_per_log10km=round(float(coef["ld"]), 3),
                                              station_terms={k: round(float(v), 3) for k, v in coef.items() if k != "ld"})
    res["nearest_km_by_class"] = near.groupby("c").d_km.median().round(2).to_dict()
    res["n_stations_by_class"] = S.groupby("c").size().to_dict()
    for k, D in V.items():
        s = D[D.c == "su sample"]
        res[k] = dict(median=D.groupby("c").p.median().round(3).to_dict(), n=D.c.value_counts().to_dict(),
                      auc_fall_gt_aval=auc_ci(D, "fall", "avalanche", "p", rng), auc_quake_gt_aval=auc_ci(D, "quake", "avalanche", "p", rng),
                      auc_quake_gt_fall=auc_ci(D, "quake", "fall", "p", rng),
                      su_lt01=round(float((s.p < 0.1).mean()), 3), su_hist=np.histogram(s.p, bins=10, range=(0, 1))[0].tolist())
    print(json.dumps(res, indent=1)); json.dump(res, open(f"{O}/pn_nearest.json", "w"), indent=1)


if __name__ == "__main__":
    main()
