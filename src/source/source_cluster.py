"""Source characterisation, step 4: cluster the sample su on the source features that passed the tests.

Feature sets (from source_tests.json and source_tests_honest.json, 30 Nov 2026):
  all_ok     the 9 features with path |rho| <= 0.3 (all but src_816_48, which follows SNR); together they separate
             rockfall from snow avalanche out of sample (leave-one-episode-out AUC 0.81, episode permutation p 0.004)
             and mass movements from icequakes / summit LF (0.90 / 0.88)
  path_pass  the 3 features with path |rho| < 0.2 (dur0_24, dur_slope_24, impacts_near): LOEO AUC 0.75 / 0.81 / 0.89
Method as src/cluster/sweep_v3.py: quantile map to a normal, NaN -> 0 (median), KMeans k = 2..K_MAX; per k:
  stability  N_BOOT refits on 80% subsamples, adjusted Rand index against the full fit
  leak       eta^2 of snr3, n_sta, mean_R, near_R, year, M on the cluster: a split along these is detectability or
             network, not source
  refs       where the Rainier reference events land (the fitted model applied to their features): share of each
             class per cluster, and for rockfall vs snow avalanche the share of episodes in each cluster
  profile    cluster medians of the raw features
  ~/miniconda3/envs/surface/bin/python src/source/source_cluster.py
--no-impacts: leave out impacts_near. With it every k has one cluster that is exactly impacts_near >= 2 (9,693 events,
ARI 1.00 at k = 2): a small count that the quantile map turns into a step, as the pulse count in sweep_v3 (30 Nov 2026).
Out: W/cluster/ (sweep_<set>.csv, labels_<set>_k<k>.csv, profile_<set>_k<k>.csv, refs_<set>_k<k>.csv)
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "cluster"))
import path_site as P                                          # noqa: E402
from sweep_v3 import eta2                                      # noqa: E402

K_MAX, N_BOOT, SEED = 8, 10, 0
O = os.path.join(P.W, "cluster")
LEAK = ["snr3", "n_sta", "mean_R", "near_R", "year", "M"]


def main():
    os.makedirs(O, exist_ok=True)
    sets = json.load(open(os.path.join(P.W, "source_tests_honest.json")))["sets"]
    if "--no-impacts" in sys.argv:
        sets = {f"{k}_noimp": [c for c in v if c != "impacts_near"] for k, v in sets.items()}
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"))
    cat = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "M"])
    S["M"] = S.id.str.replace("v2_", "", regex=False).map(dict(zip(cat.event_id.astype(str), cat.M))).astype(float)
    Fr = pd.read_parquet(os.path.join(P.W, "ref_features.parquet"))
    R = pd.read_csv(os.path.join(P.W, "refs_used.csv")); Fr = Fr.merge(R[["id", "t0"]], on="id")
    from source_tests import chain, EPISODE_D
    Fr["unit"] = ""
    for c in Fr.cls.unique():
        m = Fr.cls == c
        Fr.loc[m, "unit"] = c + "_" + pd.Series(chain(Fr.t0[m].to_numpy(), EPISODE_D), index=Fr.index[m]).astype(str)
    rng = np.random.default_rng(SEED)
    for name, cols in sets.items():
        qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED).fit(S[cols])
        X = np.nan_to_num(qt.transform(S[cols])); XR = np.nan_to_num(qt.transform(Fr[cols]))
        rows = []
        for k in range(2, K_MAX + 1):
            km = KMeans(k, n_init=10, random_state=SEED).fit(X); lab = km.labels_
            ari = []
            for b in range(N_BOOT):
                i = rng.choice(len(X), int(0.8 * len(X)), replace=False)
                ari.append(adjusted_rand_score(lab[i], KMeans(k, n_init=4, random_state=b).fit(X[i]).labels_))
            leak = {v: round(eta2(S[v].to_numpy(float), lab), 3) for v in LEAK}
            rl = km.predict(XR)
            ref = pd.crosstab(Fr.cls, rl, normalize="index").round(2)
            ep = Fr.assign(c=rl)[Fr.cls.isin(["rockfall", "snow avalanche"])].groupby(["cls", "unit"]).c.agg(lambda s: s.mode()[0])
            rows.append(dict(k=k, ari=round(float(np.mean(ari)), 3), ari_min=round(float(np.min(ari)), 3), **{f"eta2_{v}": x for v, x in leak.items()},
                             sizes=np.bincount(lab).tolist()))
            pd.DataFrame(dict(id=S.id, cluster=lab)).to_csv(os.path.join(O, f"labels_{name}_k{k}.csv"), index=False)
            S.assign(cluster=lab).groupby("cluster")[cols].median().round(3).assign(n=np.bincount(lab)).to_csv(os.path.join(O, f"profile_{name}_k{k}.csv"))
            ref.to_csv(os.path.join(O, f"refs_{name}_k{k}.csv"))
            print(f"\n[{name}] k={k} ARI {rows[-1]['ari']} (min {rows[-1]['ari_min']}) leak {leak} sizes {rows[-1]['sizes']}", flush=True)
            print(ref.to_string(), flush=True)
            print("   rockfall / avalanche episodes -> cluster:", ep.groupby(level=0).apply(lambda s: s.value_counts().to_dict()).to_dict(), flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(O, f"sweep_{name}.csv"), index=False)
        print(pd.DataFrame(rows).drop(columns="sizes").to_string(index=False), flush=True)
    print("CLUSTER_DONE")


if __name__ == "__main__":
    main()
