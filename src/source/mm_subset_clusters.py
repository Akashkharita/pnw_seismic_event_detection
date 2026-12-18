"""Do the mass-movement-like su form clusters once quake-like / LF-like su are removed? (7 Dec 2026)

Subsets of the 33,371 physics-catalog su: p_Q > 0.8, p_Q > 0.5 (mass-movement score from the references), and the
long region C (k-means k = 3 on log-scaled features, as continuum_grid.regions). On each, the continuum_grid tests
(gap curve vs Gaussian and Gaussian-copula nulls, silhouette vs null, HDBSCAN with min cluster 50 / 150, KDE modes on
PC1-3, valley depth between k-means centres for k = 2 and 3) for log_z and rank_normal scalings, all 7 features and the
timing + HF-change subset; then k-means k = 2 on log_z all 7: where the reference falls and avalanches land.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/mm_subset_clusters.py
Out: W/audit/mm_subset/result.json
"""
import os, json, warnings
import numpy as np, pandas as pd
from sklearn.cluster import KMeans, HDBSCAN
import continuum_grid as CG
warnings.filterwarnings("ignore")
O = os.path.join(CG.W, "audit", "mm_subset")
SETS = {"all7": CG.FE, "timing_evo": ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "evo_816_24_r"]}


def run(Z, rng):
    r = CG.cell(Z, "copula", rng); g = CG.cell(Z, "gauss", rng)
    r.update(k_first_gauss=g["k_first"], gap_gauss=g["gap"], valley2=CG.valley(Z, 2), valley2_null=CG.valley(CG.nulls(Z, "copula", rng)(), 2),
             hdb50=int(HDBSCAN(min_cluster_size=50).fit(Z).labels_.max() + 1), hdb150=int(HDBSCAN(min_cluster_size=150).fit(Z).labels_.max() + 1))
    return r


def main():
    os.makedirs(O, exist_ok=True)
    V = pd.read_parquet(os.path.join(CG.CAT, "events.parquet")).dropna(subset=CG.FE).reset_index(drop=True)
    Zl = CG.transform(V[CG.FE], "log_z"); km = KMeans(3, n_init=10, random_state=0).fit(Zl)
    longC = int(V.groupby(km.labels_).dur_e_bb_r.median().idxmax())
    subs = {"pQ>0.8": V.p_Q > 0.8, "pQ>0.5": V.p_Q > 0.5, "region C (long)": pd.Series(km.labels_ == longC)}
    R = pd.read_parquet(os.path.join(CG.LAB, "events.parquet")); R = R[R.group.isin(["rockfall", "ice fall", "snow avalanche", "debris flow", "Nisqually 2011"])].dropna(subset=CG.FE)
    res = {}
    for nm, m in subs.items():
        D = V[m.values].reset_index(drop=True); res[nm] = dict(n=int(len(D)), cells=[])
        for sc in ("log_z", "rank_normal"):
            for fs, cols in SETS.items():
                Z = CG.transform(D[cols], sc)
                if len(Z) > 6000:
                    Z = Z[np.random.default_rng(0).choice(len(Z), 6000, replace=False)]
                c = run(Z, np.random.default_rng(1)); c.update(scaling=sc, features=fs); res[nm]["cells"].append(c)
                print(nm, len(D), sc, fs, "k_first", c["k_first"], c["k_first_gauss"], "gap", c["gap"][:4], "sil2", c["sil2"], c["sil2_null"],
                      "valley2", c["valley2"], c["valley2_null"], "valley3", c["valley3"], c["valley3_null"], "hdb", c["hdb50"], c["hdb150"], "modes", c["modes_pc123"], flush=True)
        Z = CG.transform(D[CG.FE], "log_z"); k2 = KMeans(2, n_init=10, random_state=0).fit(Z)
        Zr = CG.transform(R[CG.FE], "log_z", ref=D[CG.FE]); lab = k2.predict(Zr)
        res[nm]["k2_sizes"] = np.bincount(k2.labels_).tolist()
        res[nm]["k2_medians"] = D.groupby(k2.labels_)[["dur_e_bb_r", "rise_bb_r", "hf_816_24_r", "evo_816_24_r", "M"]].median().round(2).to_dict(orient="index")
        res[nm]["k2_refs"] = pd.crosstab(R.group.values, lab).to_dict(orient="index")
        print(nm, "k2 sizes", res[nm]["k2_sizes"], "refs", json.dumps(res[nm]["k2_refs"], default=str), flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str); print("MM_DONE", flush=True)


if __name__ == "__main__":
    main()
