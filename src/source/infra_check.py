"""Independent check of the source features and the source clusters with the infrasound arrival rule (C79).

The rule (src/subtype/catalog_infra.py) fires on catalog su whose infrasound arrives as from a surface source; it fired on
11/18 rock/ice-fall references and 12/280 icequake + summit LF references. Its magnitude-stratified sample of located su
within 10 km of the summit since 14 Jul 2020 (data/subtype/catalog_infra.csv) has 201 firing events. Here:
  windows  every firing event + N_CTRL non-firing events per firing one from the same magnitude bin (seeded)
  fetch    12-min multi-station windows as the references (feasibility.fetch_one, up to 8 stations within 25 km)
  features source features as source_features.py (full response, sensor-epoch site terms, catalog location)
  test     (1) share of firing events per source cluster (KMeans k = 4 on the sample su, 8 features without the
               impacts count, as source_cluster.py --no-impacts), against the non-firing controls
           (2) the falls/flows-vs-icequake classifier (logistic regression on the all_ok features, trained on all the
               references of refs_used.csv) scored on firing vs non-firing events: AUC
           (3) per feature AUC firing vs non-firing
  ~/miniconda3/envs/surface/bin/python src/source/infra_check.py windows|fetch|features|test
Out: W/infra/ (windows.csv, features.parquet, infra_check.json); waveforms /data/wsd01/ak287/subtype/infra_multi
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import path_site as P                                          # noqa: E402
import source_features as SF                                   # noqa: E402
import apply as AP                                             # noqa: E402

O = os.path.join(P.W, "infra")
SUB = "infra_multi"
N_CTRL, SEED, K = 3, 0, "4"
MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]


def windows():
    os.makedirs(O, exist_ok=True)
    I = pd.read_csv(os.path.join(P.REPO, "data", "subtype", "catalog_infra.csv"))
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "lat", "lon"])
    I = I.merge(C, on="id")
    fire = I[I.fires]; rng = np.random.default_rng(SEED)
    ctrl = pd.concat([g.sample(min(len(g), N_CTRL * (fire.m_bin == b).sum()), random_state=SEED) for b, g in I[~I.fires].groupby("m_bin")])
    W = pd.concat([fire, ctrl]).assign(t0=lambda d: d.t_onset, t1=lambda d: d.t_onset, volcano="Rainier")
    W.to_csv(os.path.join(O, "windows.csv"), index=False)
    print(W.groupby(["m_bin", "fires"]).size().unstack())


def fetch():
    AP.SUB, AP.IN_CSV = SUB, os.path.join(O, "windows.csv")
    AP.fetch(8)


def features():
    W = pd.read_csv(os.path.join(O, "windows.csv"))
    wdir = os.path.join(SF.REF_W, SUB)
    files = [os.path.join(wdir, f"{i}.npz") for i in W.id if os.path.exists(os.path.join(wdir, f"{i}.npz"))]
    with Pool(16) as p:
        parts = p.map(P._one, files, chunksize=5)
    A = pd.DataFrame([r for rr in parts for r in rr]).merge(W[["id", "lat", "lon", "t0"]], on="id")
    st = pd.read_csv(os.path.join(P.REPO, "data", "trends", "stations.csv")); st["station"] = st.net + "." + st.sta
    A = A.merge(st[["station", "lat", "lon"]].rename(columns={"lat": "slat", "lon": "slon"}), on="station")
    k = 111.32 * np.cos(np.radians(P.SUMMIT[0]))
    A["R"] = np.maximum(np.hypot((A.lon - A.slon) * k, (A.lat - A.slat) * 110.57), P.R_MIN)
    A = P.add_epoch(A, P.chan_table(wdir, os.path.join(O, "chan.parquet")))
    A["station"] = P.epoch_keys(A)
    m = json.load(open(os.path.join(P.W, "model2.json"))); G = json.load(open(os.path.join(P.W, "eq_site.json")))["site"]
    Fe = SF.add_near(SF.event_feats(SF.corrected(A, m, G)), wdir).merge(W[["id", "fires", "M", "m_bin"]], on="id")
    Fe.to_parquet(os.path.join(O, "features.parquet"), index=False)
    print(len(Fe), "events with features;", Fe.fires.value_counts().to_dict(), "coverage", Fe[SF.FEATS].notna().mean().round(2).to_dict())


def test():
    from sklearn.preprocessing import QuantileTransformer
    from sklearn.cluster import KMeans
    from source_tests import auc
    from source_blind import fit_score
    Fe = pd.read_parquet(os.path.join(O, "features.parquet"))
    sets = json.load(open(os.path.join(P.W, "source_tests_honest.json")))["sets"]
    # (1) clusters: refit exactly as source_cluster.py --no-impacts (same seed) and place the events
    cols = [c for c in sets["all_ok"] if c != "impacts_near"]
    S = pd.read_parquet(os.path.join(P.W, "source_features.parquet"))
    qt = QuantileTransformer(output_distribution="normal", n_quantiles=1000, random_state=SEED).fit(S[cols])
    km = KMeans(int(K), n_init=10, random_state=SEED).fit(np.nan_to_num(qt.transform(S[cols])))
    lab0 = pd.read_csv(os.path.join(P.W, "cluster", f"labels_all_ok_noimp_k{K}.csv"))
    same = float((lab0.set_index("id").cluster.reindex(S.id).to_numpy() == km.labels_).mean())
    Fe["cluster"] = km.predict(np.nan_to_num(qt.transform(Fe[cols])))
    prof = S.assign(c=km.labels_).groupby("c").rise_near.median()
    slow = int(prof.idxmax())
    tab = pd.crosstab(Fe.cluster, Fe.fires)
    share = (tab[True] / tab.sum(1)).round(3).to_dict()
    in_slow = Fe.groupby("fires").cluster.apply(lambda c: float((c == slow).mean())).round(3).to_dict()
    by_m = Fe.groupby(["m_bin", "fires"]).cluster.apply(lambda c: float((c == slow).mean())).round(3).unstack().to_dict()
    # (2) classifier trained on the references
    Fr = pd.read_parquet(os.path.join(P.W, "ref_features.parquet"))
    tr = Fr[Fr.cls.isin(MM + ["icequake"])]
    Fe["mm_score"] = fit_score(tr, Fe, sets["all_ok"], MM)
    a_all = auc(Fe.mm_score[Fe.fires].to_numpy(), Fe.mm_score[~Fe.fires].to_numpy())
    a_m = {str(b): round(auc(g.mm_score[g.fires].to_numpy(), g.mm_score[~g.fires].to_numpy()), 3) for b, g in Fe.groupby("m_bin") if g.fires.sum() >= 5}
    # (3) features
    fa = {f: round(auc(Fe[f][Fe.fires].dropna().to_numpy(), Fe[f][~Fe.fires].dropna().to_numpy()), 3) for f in SF.FEATS}
    out = dict(n=Fe.fires.value_counts().rename(str).to_dict(), cluster_refit_agreement=round(same, 4), slow_cluster=slow,
               fire_share_by_cluster={str(k): v for k, v in share.items()}, in_slow_cluster={str(k): v for k, v in in_slow.items()},
               in_slow_by_mbin={str(k): v for k, v in by_m.items()}, classifier_auc=round(a_all, 3), classifier_auc_by_mbin=a_m, feature_auc=fa,
               cluster_counts=tab.rename(columns=str).to_dict())
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(O, "infra_check.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["windows", "fetch", "features", "test"]); a = ap.parse_args()
    {"windows": windows, "fetch": fetch, "features": features, "test": test}[a.step]()
