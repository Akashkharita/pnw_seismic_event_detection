"""Checks of the two inputs of the direct acoustic share a = (F - Q) / (S - Q) (direct_shares), which gave 21% with the
shifted-rule Q (1.15%) and ~12% with the C79 quake fire rate (4.3%) as Q.

  Q  shift     false-alarm rate vs the shift of the expected acoustic time (SHIFTS s): flat = chance level
     quakes    reference icequakes + summit LF (infrasound.py refs): fire rate at shift 0 vs shifted. Equal = their 4.3%
               is chance; higher = time-locked sound from those events (then it is not a false alarm of the rule),
               and the residual (infra peak - seismic peak - d / C_AIR) of their coherent arrays shows where it sits
  S  k         threshold consistency: fires_k = >= k coherent arrays (k = 2..6), S_k = P(>= k | acoustic) from the same
               propagation model, a_k = (F_k - Q_k) / (S_k - Q_k). A calibrated S gives the same a at every k
     cond      model refitted on pairs whose other arrays alone reach >= 4 or 5 (louder events): mean S vs the >= 3 model,
               a measure of the selection on loud sources
     refs      reference rock/ice falls (and quakes) matched to scan events by time: observed fire rate vs mean S
  95% CI: day-block bootstrap (NB) of the events, model fixed
  ~/miniconda3/envs/surface/bin/python src/subtype/qs_check.py
Out: /data/wsd01/ak287/subtype/infra_scan/qs_check/result.json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import infra_scan as IS                                        # noqa: E402
import infrasound as I                                         # noqa: E402
import infra_geometry as G                                     # noqa: E402

O = os.path.join(IS.D, "qs_check")
SHIFTS = [40.0, 60.0, 80.0, 100.0, 120.0, 140.0, 160.0, 180.0]
Q_SHIFTS = [100.0, 140.0, 180.0]                               # direct_shares
KS = [2, 3, 4, 5, 6]
NB, SEED = 200, 0


def coh(A, shift):
    return (A.snr >= I.DET_DB) & ((A.tp - A.s_t - A.d / I.C_AIR - shift).abs() <= I.RULE_S)


def fires(A, shift, k=I.RULE_N):
    g = coh(A, shift).groupby(A.id).agg(["sum", "size"])
    return (g["size"] >= 3) & (g["sum"] >= k)


def ref_arrivals():
    X = pd.read_csv(os.path.join(I.D, "features.csv"))
    rows = []
    for r in X.itertuples():
        p = os.path.join(I.D, f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        _, s_t = I.seismic_peak(r.id)
        if not np.isfinite(s_t):
            continue
        z = np.load(p, allow_pickle=True)
        for x, fs, d, nm in zip(z["data"], z["fs"], z["dist"], z["stations"]):
            snr, tp = I.snr_and_peak(np.asarray(x, float), fs)
            if np.isfinite(snr):
                rows.append((r.id, r.cls, str(nm).split(".")[1], float(d), float(snr), float(tp), float(s_t)))
    return pd.DataFrame(rows, columns=["id", "cls", "sta", "d", "snr", "tp", "s_t"]), X


def model_p(P, cond):
    from sklearn.linear_model import LogisticRegression
    arrays = sorted(P.sta.unique())
    n_coh = P.groupby("id").coh.transform("sum")
    L = P[(n_coh - P.coh) >= cond]
    m = LogisticRegression(C=100, max_iter=2000).fit(G.design(L, arrays), L.coh)
    return m.predict_proba(G.design(P, arrays))[:, 1], len(L)


def sens_k(P, p):
    out = {}
    for i, v in pd.Series(p, index=P.index).groupby(P.id):
        v = v.to_numpy()
        q = np.zeros(len(v) + 1); q[0] = 1.0
        for x in v:
            q[1:] = q[1:] * (1 - x) + q[:-1] * x; q[0] *= (1 - x)
        out[i] = [float(q[k:].sum()) for k in KS]
    return pd.DataFrame.from_dict(out, orient="index", columns=[f"S{k}" for k in KS])


def main():
    os.makedirs(O, exist_ok=True); rng = np.random.default_rng(SEED)
    A = pd.read_parquet(os.path.join(IS.D, "direct", "arrivals.parquet"))
    E = pd.read_parquet(os.path.join(IS.D, "direct", "events.parquet"))   # direct_shares sample (REDPy time cut)
    A = A[A.id.isin(E.id)]
    res = dict(n=len(E))
    dcode, dn = pd.factorize(E.day)
    boots = [np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode].astype(float) for _ in range(NB)]

    def ci(v):
        b = [np.average(v, weights=w) for w in boots]
        return [round(float(np.mean(v)), 4)] + np.round(np.percentile(b, [2.5, 97.5]), 4).tolist()

    # Q vs shift
    res["q_shift"] = {f"{s:.0f}": ci(E.id.map(fires(A, s)).fillna(False).to_numpy(float)) for s in SHIFTS}
    print("Q vs shift", res["q_shift"], flush=True)

    # quake and fall references
    R, X = ref_arrivals()
    rq = {}
    for name, cl in [("rock/ice fall", ["rockfall", "ice fall"]), ("icequake", ["icequake"]), ("summit LF", ["summit LF"]),
                     ("quakes (icequake + summit LF)", ["icequake", "summit LF"]), ("snow avalanche + debris flow", ["snow avalanche", "debris flow"])]:
        B = R[R.cls.isin(cl)]; ids = B.id.unique()
        f0 = fires(B, 0.0).reindex(ids).fillna(False); fq = np.mean([fires(B, s).reindex(ids).fillna(False) for s in Q_SHIFTS], 0)
        far = B[B.d >= 6]; f0far = fires(far, 0.0).reindex(ids).fillna(False)
        c = B[coh(B, 0.0)]; c = c[c.id.isin(f0[f0].index)]
        rq[name] = dict(n=len(ids), fire=round(float(f0.mean()), 4), n_fire=int(f0.sum()), shifted=round(float(fq.mean()), 4),
                        fire_far_arrays_only=round(float(f0far.mean()), 4),
                        fired_ids=list(f0[f0].index), fired_residual_median_abs=round(float((c.tp - c.s_t - c.d / I.C_AIR).abs().median()), 2) if len(c) else None,
                        fired_min_array_km=round(float(c.groupby("id").d.min().median()), 1) if len(c) else None)
        print("refs", name, {k: v for k, v in rq[name].items() if k != "fired_ids"}, flush=True)
    res["refs_rule"] = rq
    # residual histogram (coherent-SNR arrays, 2 s bins) for fired quakes vs fired su
    bins = np.arange(-10, 12, 2)
    Rq = R[R.cls.isin(["icequake", "summit LF"]) & (R.snr >= I.DET_DB)]
    Rq = Rq[Rq.id.isin(rq["quakes (icequake + summit LF)"]["fired_ids"])]
    Af = A[(A.snr >= I.DET_DB) & A.id.isin(E.id[E.fire > 0])]
    res["residual_hist"] = dict(bins=bins.tolist(),
                                quakes_fired=np.histogram(Rq.tp - Rq.s_t - Rq.d / I.C_AIR, bins)[0].tolist(),
                                su_fired=np.histogram(Af.tp - Af.s_t - Af.d / I.C_AIR, bins)[0].tolist())
    print("residual hist", res["residual_hist"], flush=True)

    # S: threshold consistency, two conditioning levels
    P = pd.read_parquet(os.path.join(G.O, "pairs.parquet")); P = P[P.id.isin(E.id)].reset_index(drop=True)
    Fk = {k: E.id.map(fires(A, 0.0, k)).fillna(False).to_numpy(float) for k in KS}
    Qk = {k: np.mean([E.id.map(fires(A, s, k)).fillna(False).to_numpy(float) for s in Q_SHIFTS], 0) for k in KS}
    for cond in [3, 4, 5]:
        p, nfit = model_p(P, cond)
        Sk = sens_k(P, p).reindex(E.id).fillna(0)
        tab = {}
        for k in KS:
            f, q, s = Fk[k], Qk[k], Sk[f"S{k}"].to_numpy()
            a = lambda w: (np.average(f, weights=w) - np.average(q, weights=w)) / (np.average(s, weights=w) - np.average(q, weights=w))
            b = [a(w) for w in boots]
            tab[k] = dict(F=round(float(f.mean()), 4), Q=round(float(q.mean()), 4), S=round(float(s.mean()), 4),
                          a=round(float(a(np.ones(len(E)))), 3), ci=np.round(np.percentile(b, [2.5, 97.5]), 3).tolist())
        res[f"threshold_cond{cond}"] = dict(n_fit_pairs=nfit, mean_p=round(float(p.mean()), 4), k=tab)
        print(f"cond >= {cond} others: fit pairs {nfit}, mean pair p {p.mean():.4f}", flush=True)
        for k, v in tab.items():
            print(f"   k {k}: F {v['F']} Q {v['Q']} S {v['S']} a {v['a']} {v['ci']}", flush=True)
        if cond == 3:
            E["S3"] = Sk["S3"].to_numpy()

    # references matched to scan events
    V = I.events()[["id", "cls", "t"]]
    t = pd.to_datetime(E.t_onset, utc=True, format="ISO8601").values.astype("datetime64[s]").astype(np.int64)
    o = np.argsort(t); ts = t[o]
    rows = []
    for r in V.itertuples():
        tv = r.t.value // 10 ** 9
        j = np.searchsorted(ts, tv - 60); k = np.searchsorted(ts, tv + 180)
        if k > j:
            e = E.iloc[o[j:k]]; e = e.iloc[[int(np.argmax(e.M.to_numpy()))]]
            rows.append(dict(id=r.id, cls=r.cls, fire=float(e.fire.iloc[0]), S=float(e.S3.iloc[0]), M=float(e.M.iloc[0])))
    Mt = pd.DataFrame(rows)
    res["refs_in_scan"] = Mt.groupby("cls").agg(n=("id", "size"), fire=("fire", "mean"), S=("S", "mean"), M=("M", "median")).round(3).to_dict("index")
    print("refs in scan", res["refs_in_scan"], flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
