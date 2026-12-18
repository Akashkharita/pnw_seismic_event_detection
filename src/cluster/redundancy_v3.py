"""What are the surface events? Step 3 (catalog v3): do the k=4 boxes survive when every idea gets one vote?

The 48 features of sweep_v3.py --drop-pulses overlap (25 pairs |Spearman| > 0.8; pitch has ~14 related features), so
KMeans on them weights pitch and length many times over. Re-sort the same su sample three ways that remove the
double-counting, and compare with the baseline k=4 boxes (sweep_nopulse/labels_k4.csv):
  family    each feature scaled by 1/sqrt(features in its family): the five families (long window, short window,
            pitch, pitch over time, across stations; dashboard/cluster_explainer/build_features.py) get equal votes
  pruned    one feature per idea: features grouped by average-linkage clustering on 1 - |Spearman| cut at RHO_CUT, the
            member most correlated with the rest of its group kept
  pca       principal components of the 48 to PCA_VAR of the variance, whitened (each independent direction one vote)
For each: k = 2..K_MAX with N_BOOT stability as sweep_v3.py, and at k=4 the adjusted Rand index against the baseline,
the share of events in the best-matched box (Hungarian matching), the baseline x new contingency table, eta^2 of
pitch / length / snr3 / M and the anchors' boxes.
  ~/miniconda3/envs/surface/bin/python src/cluster/redundancy_v3.py
Out: /data/wsd01/ak287/cluster_v3/redundancy/ (summary.json, sweep_<variant>.csv, labels_<variant>_k4.csv)
"""
import os, sys, json
import numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.spatial.distance import squareform
from scipy.optimize import linear_sum_assignment

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "dashboard", "cluster_explainer"))
from build_features import FEATS                              # noqa: E402  (feature -> family)
from sweep_v3 import eta2                                     # noqa: E402

W = "/data/wsd01/ak287/cluster_v3"
O = os.path.join(W, "redundancy")
K_MAX, N_BOOT, SEED, RHO_CUT, PCA_VAR = 6, 10, 0, 0.7, 0.90


def sweep(X, name):
    rng = np.random.default_rng(SEED)
    rows, labs = [], {}
    for k in range(2, K_MAX + 1):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        aris = []
        for b in range(N_BOOT):
            i = rng.choice(len(X), int(0.8 * len(X)), replace=False)
            aris.append(adjusted_rand_score(km.labels_[i], KMeans(k, n_init=4, random_state=b).fit(X[i]).labels_))
        rows.append(dict(variant=name, k=k, ari=round(float(np.mean(aris)), 3), ari_min=round(float(np.min(aris)), 3),
                         smallest=round(float(np.bincount(km.labels_).min() / len(X)), 3)))
        labs[k] = km
        print(rows[-1], flush=True)
    return pd.DataFrame(rows), labs


def main():
    os.makedirs(O, exist_ok=True)
    S = pd.read_csv(os.path.join(W, "sample.csv"))
    F = pd.read_csv(os.path.join(W, "features.csv")).merge(S[["id", "label", "snr3"]], on="id")
    cat = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "M"])
    F["M"] = F.id.str.replace("v2_", "", regex=False).map(dict(zip(cat.event_id.astype(str), cat.M))).astype(float)
    cols = list(FEATS)
    su = F[F.label == "su"].reset_index(drop=True); an = F[F.label != "su"].reset_index(drop=True)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED).fit(su[cols])
    X = np.nan_to_num(qt.transform(su[cols])); XA = np.nan_to_num(qt.transform(an[cols]))
    base = pd.read_csv(os.path.join(W, "sweep_nopulse", "labels_k4.csv")).set_index("id").cluster
    g0 = base.loc[su.id].to_numpy()
    # box order low -> high spectral centroid, as the dashboard
    o0 = np.argsort([np.median(su.spec_centroid_hz[g0 == c]) for c in range(4)]); r0 = np.empty(4, int); r0[o0] = range(4); g0 = r0[g0]

    fam = np.array([FEATS[c][0] for c in cols])
    wts = np.array([1 / np.sqrt((fam == f).sum()) for f in fam])
    rho = su[cols].rank().corr().abs().fillna(0).to_numpy()
    Z = linkage(squareform(1 - rho, checks=False), "average")
    grp = fcluster(Z, 1 - RHO_CUT, "distance")
    keep = []
    for gi in np.unique(grp):
        m = np.where(grp == gi)[0]
        keep.append(m[np.argmax(rho[np.ix_(m, m)].mean(1))] if len(m) > 1 else m[0])
    keep = sorted(keep)
    pca = PCA(PCA_VAR, whiten=True, random_state=SEED).fit(X)
    V = {"family": (X * wts, XA * wts), "pruned": (X[:, keep], XA[:, keep]), "pca": (pca.transform(X), pca.transform(XA))}
    info = dict(family={f: int((fam == f).sum()) for f in np.unique(fam)}, pruned=[cols[i] for i in keep],
                pruned_groups={cols[keep[j]]: [cols[i] for i in np.where(grp == grp[keep[j]])[0]] for j in range(len(keep))},
                pca_components=int(pca.n_components_))
    print("pruned keeps", len(keep), "of 48:", info["pruned"], "\nPCA components:", pca.n_components_, flush=True)

    summary = dict(info=info, baseline_n=np.bincount(g0).tolist(), variants={})
    allsw = []
    for name, (Xv, XAv) in V.items():
        sw, labs = sweep(Xv, name); allsw.append(sw)
        km = labs[4]; g = km.labels_
        ct = pd.crosstab(g0, g).reindex(index=range(4), columns=range(4), fill_value=0).to_numpy()
        r, c = linear_sum_assignment(-ct)                     # match new boxes to baseline boxes
        mp = dict(zip(c, r)); g = np.array([mp[x] for x in g]); ga = np.array([mp[x] for x in km.predict(XAv)])
        ct = pd.crosstab(g0, g).reindex(index=range(4), columns=range(4), fill_value=0).to_numpy()
        same = float(np.trace(ct) / ct.sum())
        prof = [dict(n=int((g == b).sum()), centroid_hz=round(float(su.spec_centroid_hz[g == b].median()), 2),
                     dur10_s=float(su.L_dur10_s[g == b].median()), similarity=round(float(su.M_env_similarity[g == b].median()), 2),
                     snr3=round(float(su.snr3[g == b].median()), 1),
                     anchors={l: int((ga[an.label == l] == b).sum()) for l in ["eq", "px", "noise"]}) for b in range(4)]
        summary["variants"][name] = dict(
            ari_vs_baseline=round(float(adjusted_rand_score(g0, g)), 3), same_box=round(same, 3), table=ct.tolist(),
            stability_k4=float(sw[sw.k == 4].ari.iloc[0]),
            eta=dict(pitch=round(eta2(su.spec_centroid_hz.to_numpy(), g), 3), length=round(eta2(np.log10(su.L_dur10_s.clip(lower=1)).to_numpy(), g), 3),
                     similarity=round(eta2(su.M_env_similarity.to_numpy(), g), 3), snr3=round(eta2(su.snr3.to_numpy(), g), 3), M=round(eta2(su.M.to_numpy(), g), 3)),
            boxes=prof)
        pd.DataFrame(dict(id=su.id, box=g)).to_csv(os.path.join(O, f"labels_{name}_k4.csv"), index=False)
        print(name, "ARI vs baseline", summary["variants"][name]["ari_vs_baseline"], "same box", round(same, 3), flush=True)
    summary["baseline"] = dict(eta=dict(pitch=round(eta2(su.spec_centroid_hz.to_numpy(), g0), 3), length=round(eta2(np.log10(su.L_dur10_s.clip(lower=1)).to_numpy(), g0), 3),
                                        similarity=round(eta2(su.M_env_similarity.to_numpy(), g0), 3), snr3=round(eta2(su.snr3.to_numpy(), g0), 3), M=round(eta2(su.M.to_numpy(), g0), 3)))
    pd.concat(allsw).to_csv(os.path.join(O, "sweeps.csv"), index=False)
    json.dump(summary, open(os.path.join(O, "summary.json"), "w"), indent=1)
    print(json.dumps({k: {kk: v[kk] for kk in ("ari_vs_baseline", "same_box", "stability_k4", "eta")} for k, v in summary["variants"].items()}, indent=1))
    print("REDUNDANCY_DONE")


if __name__ == "__main__":
    main()
