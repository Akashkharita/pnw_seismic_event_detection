"""What are the surface events? Step 2 (catalog v3): choose k on the physical features of su_cluster.py --v3.

Clusters only the su sample (anchors eq / px / v2 noise are placed afterwards with the fitted model, to see where they
land). Features: every long-event, envelope/spectral and multi-station feature of features.csv except the ones that
are size or network by construction (L_snr_db, n_sta_rec, M_n_sta); each feature quantile-mapped to a normal (heavy
tails, mixed units), NaN -> 0 (the median). KMeans for k = 2..K_MAX, and for each k:
  silhouette    on a SIL_N subsample (circular: same space as the clustering; for continuity with su_sweep_k.py)
  stability     N_BOOT refits on 80% subsamples, adjusted Rand index against the full fit on the shared events
  leak          eta^2 of size / network / time variables on the cluster (snr3, n_sta_rec, year, M) and Cramer's V of
                tier: a partition that follows these is a detectability split, not a source split
  anchors       share of each cluster among the eq, px and noise anchors placed by the fitted model
  ~/miniconda3/envs/surface/bin/python src/cluster/sweep_v3.py [--drop-pulses]
--drop-pulses: also leave out L_n_pulses and L_pulse_spacing_s. With them k=2 is single- vs multi-pulse windows
(ARI 1.00, pulse spacing 0 vs 21 s): a count with a point mass at 1 that the quantile map turns into a step and that
dominates every k (29 Nov 2026). Out dir sweep_nopulse.
Out: /data/wsd01/ak287/cluster_v3/sweep/ (sweep.csv, labels_k<k>.csv, profile_k<k>.csv)
"""
import os, sys
import numpy as np, pandas as pd
from sklearn.preprocessing import QuantileTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

W = "/data/wsd01/ak287/cluster_v3"
O = os.path.join(W, "sweep")
K_MAX, N_BOOT, SIL_N, SEED = 10, 10, 8000, 0
NOT_FEATURES = ["id", "best_stations", "L_snr_db", "n_sta_rec", "M_n_sta"]
if "--drop-pulses" in sys.argv:
    NOT_FEATURES += ["L_n_pulses", "L_pulse_spacing_s"]
    O = os.path.join(W, "sweep_nopulse")


def eta2(y, g):
    """Share of the variance of y explained by the groups g (correlation ratio squared)."""
    ok = np.isfinite(y)
    y, g = y[ok], g[ok]
    m = y.mean()
    return float(sum((y[g == c].mean() - m) ** 2 * (g == c).sum() for c in np.unique(g)) / ((y - m) ** 2).sum())


def cramer_v(a, b):
    t = pd.crosstab(a, b).to_numpy().astype(float)
    e = t.sum(1, keepdims=True) * t.sum(0, keepdims=True) / t.sum()
    return float(np.sqrt(((t - e) ** 2 / e).sum() / t.sum() / (min(t.shape) - 1)))


def main():
    os.makedirs(O, exist_ok=True)
    S = pd.read_csv(os.path.join(W, "sample.csv"))
    F = pd.read_csv(os.path.join(W, "features.csv")).merge(S[["id", "label", "tier", "snr3", "year"]], on="id")
    cat = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "M"])
    F["M"] = F.id.str.replace("v2_", "", regex=False).map(
        dict(zip(cat.event_id.astype(str), cat.M))).astype(float)
    cols = [c for c in F.columns if c not in NOT_FEATURES + ["label", "tier", "snr3", "year", "M"]]
    su = F[F.label == "su"].reset_index(drop=True)
    an = F[F.label != "su"].reset_index(drop=True)
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED).fit(su[cols])
    X = np.nan_to_num(qt.transform(su[cols])); XA = np.nan_to_num(qt.transform(an[cols]))
    print(f"{len(su)} su, {len(an)} anchors, {len(cols)} features", flush=True)
    rng = np.random.default_rng(SEED)
    sil_i = rng.choice(len(X), min(SIL_N, len(X)), replace=False)
    rows = []
    for k in range(2, K_MAX + 1):
        km = KMeans(k, n_init=10, random_state=SEED).fit(X)
        g = km.labels_
        aris = []
        for b in range(N_BOOT):
            i = rng.choice(len(X), int(0.8 * len(X)), replace=False)
            gb = KMeans(k, n_init=4, random_state=b).fit(X[i]).labels_
            aris.append(adjusted_rand_score(g[i], gb))
        ga = km.predict(XA)
        r = dict(k=k, silhouette=round(float(silhouette_score(X[sil_i], g[sil_i])), 3),
                 ari=round(float(np.mean(aris)), 3), ari_min=round(float(np.min(aris)), 3),
                 smallest=round(float(np.bincount(g).min() / len(g)), 3),
                 eta_snr3=round(eta2(su.snr3.to_numpy(), g), 3), eta_nsta=round(eta2(su.n_sta_rec.to_numpy(float), g), 3),
                 eta_year=round(eta2(su.year.to_numpy(float), g), 3), eta_M=round(eta2(su.M.to_numpy(), g), 3),
                 V_tier=round(cramer_v(su.tier, g), 3),
                 eta_centroid=round(eta2(su.spec_centroid_hz.to_numpy(), g), 3),
                 eta_dur=round(eta2(np.log10(su.L_dur50_s.clip(lower=0.1)).to_numpy(), g), 3))
        for lab in ["eq", "px", "noise"]:
            m = an.label == lab
            r[f"{lab}_max_share"] = round(float(np.bincount(ga[m], minlength=k).max() / m.sum()), 3)
            r[f"{lab}_cluster"] = int(np.bincount(ga[m], minlength=k).argmax())
        rows.append(r)
        print(r, flush=True)
        lab = pd.concat([su[["id", "label"]].assign(cluster=g), an[["id", "label"]].assign(cluster=ga)])
        lab.to_csv(os.path.join(O, f"labels_k{k}.csv"), index=False)
        prof = pd.concat([su.assign(cluster=g), an.assign(cluster=ga + 100 * 0)])
        p = prof.groupby(["label", "cluster"])[cols + ["snr3", "M", "n_sta_rec"]].median().round(3)
        p.insert(0, "n", prof.groupby(["label", "cluster"]).size())
        p.to_csv(os.path.join(O, f"profile_k{k}.csv"))
    pd.DataFrame(rows).to_csv(os.path.join(O, "sweep.csv"), index=False)
    print(pd.DataFrame(rows).to_string(index=False))
    print("SWEEP_DONE")


if __name__ == "__main__":
    main()
