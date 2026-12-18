"""Clustering of 2020+ su on infrasound + duration (4 Dec 2026): do new groups appear?

Events: clustering-sample su (scores.parquet), 2020+, in the infrasound scan; main set = audibility sens >= SENS_MIN, so
a silent event is informative (its arrays should have heard a typical sound source). References (rock fall, ice fall,
snow avalanche, debris flow, icequake, summit LF; 2020+) measured the same way and placed on the result.
Features
  log_dur    log10 nearest-station duration (rock_aval_clean.measure: 1-20 Hz 2-s RMS above max(1/4 peak, 2x noise))
  coh_frac   share of the infrasound sites with a coherent arrival (peak >= DET_DB within RULE_S of seismic peak + d/c)
  rise_frac  rise time / duration (variant only)
Tests (standardised features)
  GMM        BIC for k = 1..6 (full covariance); cluster sizes and medians for the BIC-best k; references per cluster
  1-D        log_dur: GMM BIC 1 vs 2 components within heard (>= RULE_N coherent sites) and within silent events
  null       cluster_validity.metrics (gap statistic etc. against a Gaussian with the same covariance); coh_frac is
             zero-heavy, so a 'heard vs silent' split is expected and is not by itself a new type
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/infra_dur_cluster.py
Out: W/infra_dur_cluster/{events.parquet, refs.parquet, result.json}
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import path_site as P                                          # noqa: E402
import cluster_validity as CV                                  # noqa: E402
W = P.W; O = os.path.join(W, "infra_dur_cluster")
IS = "/data/wsd01/ak287/subtype/infra_scan"
SENS_MIN, KMAX, SEED = 0.5, 6, 0
REF_CLS = ["rockfall", "ice fall", "snow avalanche", "debris flow", "icequake", "summit LF"]


def _dur(a):
    import rock_aval_clean as RA
    eid, wdir, sta = a
    if not os.path.exists(os.path.join(wdir, f"{eid}.npz")):
        return dict(id=eid)
    try:
        return RA.measure(pd.Series(dict(id=eid, wdir=wdir, near_sta=sta)))
    except Exception:
        return dict(id=eid)


def coh_table(A):
    import qs_check as QC, infrasound as I
    c = QC.coh(A, 0.0)
    g = c.groupby(A.id).agg(["sum", "size"])
    return pd.DataFrame(dict(n_coh=g["sum"], n_sites=g["size"], coh_frac=g["sum"] / g["size"], heard=(g["size"] >= 3) & (g["sum"] >= I.RULE_N)))


def events():
    S = pd.read_parquet(os.path.join(W, "scoring", "scores.parquet"))
    S = S[pd.to_datetime(S.t, utc=True).dt.year >= 2020]
    I = pd.read_parquet(os.path.join(IS, "direct", "events.parquet"), columns=["id", "sens", "surf_elev_km", "d_summit_km"])
    S = S.merge(I, on="id")
    F = pd.read_parquet(os.path.join(W, "source_features.parquet"), columns=["id", "near_sta"]).set_index("id").near_sta
    with Pool(16) as pool:
        D = pd.DataFrame(pool.map(_dur, [(i, os.path.join(P.CL, "wave_multi"), F.get(i)) for i in S.id], chunksize=16))
    A = pd.read_parquet(os.path.join(IS, "direct", "arrivals.parquet")); A = A[A.id.isin(S.id)]
    S = S.merge(D, on="id", how="left").merge(coh_table(A), left_on="id", right_index=True, how="left")
    S["month"] = pd.to_datetime(S.t, utc=True).dt.month
    return S


def refs():
    import qs_check as QC
    U = pd.read_csv(os.path.join(W, "refs_used.csv")); U = U[U.cls.isin(REF_CLS)]
    U = U[pd.to_datetime(U.t0, utc=True, format="ISO8601").dt.year >= 2020]
    F = pd.read_parquet(os.path.join(W, "ref_features.parquet"), columns=["id", "near_sta"]).set_index("id").near_sta
    with Pool(16) as pool:
        D = pd.DataFrame(pool.map(_dur, [(r.id, r.wdir, F.get(r.id)) for r in U.itertuples()], chunksize=4))
    R = QC.ref_arrivals()[0].drop(columns="cls")
    U = U.merge(D, on="id", how="left").merge(coh_table(R[R.id.isin(U.id)]), left_on="id", right_index=True, how="left")
    C = pd.read_csv(os.path.join(W, "rock_aval_clean", "features.csv"), usecols=["id", "group"])
    return U.merge(C, on="id", how="left")


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    S = events(); R = refs()
    S.to_parquet(os.path.join(O, "events.parquet"), index=False); R.to_parquet(os.path.join(O, "refs.parquet"), index=False)
    for d in (S, R):
        d["log_dur"] = np.log10(d.dur_s.clip(lower=1)); d["rise_frac"] = d.rise_s / d.dur_s.clip(lower=1)
    res = dict(n_all=len(S))
    M = S[(S.sens >= SENS_MIN) & S.dur_s.notna() & (S.dur_s > 0) & S.coh_frac.notna()].reset_index(drop=True)
    res["n_main"] = len(M); res["heard_share"] = round(float(M.heard.mean()), 3)
    for name, cols in [("dur+infra", ["log_dur", "coh_frac"]), ("dur+infra+rise", ["log_dur", "coh_frac", "rise_frac"])]:
        sc = StandardScaler().fit(M[cols]); X = sc.transform(M[cols])
        bic = [float(GaussianMixture(k, covariance_type="full", n_init=3, random_state=SEED).fit(X).bic(X)) for k in range(1, KMAX + 1)]
        kb = int(np.argmin(bic)) + 1; gm = GaussianMixture(kb, covariance_type="full", n_init=5, random_state=SEED).fit(X)
        lab = gm.predict(X); M[f"cl_{name}"] = lab
        desc = M.groupby(lab).agg(n=("id", "size"), dur=("dur_s", "median"), coh_frac=("coh_frac", "median"), heard=("heard", "mean"),
                                 rise_frac=("rise_frac", "median"), p_A=("p_A", "median"), M_=("M", "median"),
                                 elev=("surf_elev_km", "median"), winter=("month", lambda m: float(m.isin([12, 1, 2, 3, 4]).mean())))
        Rr = R.dropna(subset=cols)
        rl = gm.predict(sc.transform(Rr[cols]))
        rtab = pd.crosstab(Rr.group.fillna(Rr.cls).values, rl)
        res[name] = dict(bic=[round(b, 1) for b in bic], k_best=kb, clusters=desc.round(3).to_dict(orient="index"),
                         refs=rtab.to_dict(orient="index"), validity=CV.metrics(X, rng, name))
        print(name, "BIC best k", kb, [round(b) for b in bic], flush=True)
        print(desc.round(2).to_string(), flush=True); print(rtab.to_string(), flush=True)
        print("validity", {k: v for k, v in res[name]["validity"].items() if k in ("k_gap", "hdbscan", "bic_best", "k_bic")}, flush=True)
    one = {}
    for tag, d in [("heard", M[M.heard]), ("silent", M[~M.heard.astype(bool)])]:
        x = d.log_dur.values[:, None]
        b = [float(GaussianMixture(k, n_init=3, random_state=SEED).fit(x).bic(x)) for k in (1, 2, 3)]
        one[tag] = dict(n=len(d), bic_1_2_3=[round(v, 1) for v in b], dur_median=float(d.dur_s.median()),
                        dur_q=[float(q) for q in d.dur_s.quantile([0.1, 0.25, 0.75, 0.9])])
    res["log_dur_1d"] = one; print("1-D log duration", one, flush=True)
    M.to_parquet(os.path.join(O, "main.parquet"), index=False)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    print("IDC_DONE", flush=True)


if __name__ == "__main__":
    main()
