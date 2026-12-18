"""Can multi-station envelope templates make the seismic estimate of the acoustic share sensitive enough for a
pre-2020 trend? acoustic_latent (--bridge) passed its criteria, but the model moves by only m1 - m0 = 0.077 per unit
change of the true acoustic share (attenuation), so its pre-2020 slope is uninformative (+5 [-12, +23] pts/decade).

  sim    multi-station 2-8 Hz log-envelope similarity (source/envelope_templates: env_sample.npz, shape and amp
         versions, max over a common lag of the mean station correlation, >= 3 common stations) of every domain
         sample su (<= 10 km, M >= 0, located, 2010-2025) to two template sets from the 2020+ infrasound events:
           heard   fired with n_coh >= HEARD_N arrays (clear acoustic sources)
           silent  not fired with sensitivity S >= SILENT_S (cond-4 model; mostly non-acoustic)
  model  template features per event, templates within EXCL_D days of the event excluded (no self or same-episode
         match): top-1 and mean top-5 similarity to heard and to silent, heard minus silent (top-5), for both
         versions; plus the reference-template scores of envelope_templates.scan (rockfall, ice fall, snow avalanche).
         Same latent EM as acoustic_latent --bridge (train 2020-07..2022-08), base features + template features.
Pre-set criteria (before the run):
  T1  attenuation m1 - m0 >= 0.25 (soft-label means of the out-of-fold a(x); 0.077 without templates)
  T2  held-out log-likelihood gain over the base bridge model, month-bootstrap 95% CI > 0
  T3  era shift (2010-19 vs the training window) within elevation x distance bins, AUC <= 0.70
  Only when all pass: yearly share 2010-2025 corrected for attenuation, (mean a - m0) / (m1 - m0), with the slope
  per decade; 95% CI from a day-block bootstrap with the fold models as an ensemble.
  OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/subtype/acoustic_templates.py sim|model
Out: /data/wsd01/ak287/subtype/infra_scan/templates/ (sim_shape.npy, sim_amp.npy, meta.npz, result.json)
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "source"))
import acoustic_latent as AL                                   # noqa: E402
import envelope_templates as ET                                # noqa: E402

O = os.path.join(AL.IS.D, "templates")
ENV = "/data/wsd01/ak287/source/epoch/templates"                 # envelope_templates output (epoch run)
HEARD_N, SILENT_S, EXCL_D, TOPK, NB, SEED = 4, 0.6, 15, 5, 300, 0
REF_SCORES = ["shape_snow avalanche", "shape_rockfall", "shape_ice fall", "amp_snow avalanche", "amp_rockfall", "amp_ice fall"]
_G = {}


def _sim(i):
    return ET.sim_one(_G["Fq"][i], _G["mq"][i], _G["Ft"], _G["mt"]).astype(np.float16)


def sim():
    os.makedirs(O, exist_ok=True)
    D, T, _ = AL.data()
    G = pd.read_parquet(os.path.join(AL.IS.D, "geometry", "events.parquet"), columns=["id", "n_coh"])
    T = T.merge(G, on="id")
    heard = T[(T.fire > 0) & (T.n_coh >= HEARD_N)]; silent = T[(T.fire == 0) & (T.S >= SILENT_S)]
    Z = np.load(os.path.join(ENV, "env_sample.npz")); ids = pd.Index(Z["ids"])
    D = D[D.id.isin(ids)].reset_index(drop=True)
    tm = pd.concat([heard.assign(kind="heard"), silent.assign(kind="silent")])
    tm = tm[tm.id.isin(ids)].reset_index(drop=True)
    print(len(D), "queries;", tm.kind.value_counts().to_dict(), "templates", flush=True)
    E = Z["E"]
    for mode in ["shape", "amp"]:
        Fq, mq = ET.prep(E[ids.get_indexer(D.id)], mode); Ft, mt = ET.prep(E[ids.get_indexer(tm.id)], mode)
        _G.update(Fq=Fq, mq=mq, Ft=Ft, mt=mt)
        with Pool(16) as pool:
            S = np.array(pool.map(_sim, range(len(D)), chunksize=50))
        np.save(os.path.join(O, f"sim_{mode}.npy"), S); print(mode, S.shape, flush=True)
        del Fq, Ft
    np.savez(os.path.join(O, "meta.npz"), q_ids=D.id.to_numpy(), t_ids=tm.id.to_numpy(), t_kind=tm.kind.to_numpy(),
             t_time=tm.t.values.astype("datetime64[s]").astype(np.int64), q_time=D.t.values.astype("datetime64[s]").astype(np.int64))
    print("SIM_DONE")


def tfeatures(meta):
    out = {}
    excl = np.abs(meta["q_time"][:, None] - meta["t_time"][None]) <= EXCL_D * 86400
    for mode in ["shape", "amp"]:
        S = np.load(os.path.join(O, f"sim_{mode}.npy")).astype(np.float32)
        S[excl] = np.nan
        for kind in ["heard", "silent"]:
            X = S[:, meta["t_kind"] == kind]
            Xs = -np.sort(-np.where(np.isfinite(X), X, -np.inf), 1)[:, :TOPK]
            Xs[~np.isfinite(Xs)] = np.nan
            out[f"{mode}_{kind}_top1"] = Xs[:, 0]; out[f"{mode}_{kind}_top5"] = np.nanmean(Xs, 1)
        out[f"{mode}_diff5"] = out[f"{mode}_heard_top5"] - out[f"{mode}_silent_top5"]
    return pd.DataFrame(out).assign(id=meta["q_ids"])


def attenuation(a, f, S, Q):
    l1 = a * np.where(f > 0, S, 1 - S); l0 = (1 - a) * np.where(f > 0, Q, 1 - Q); w = l1 / (l1 + l0)
    return np.average(a, weights=w), np.average(a, weights=1 - w)


def model():
    rng = np.random.default_rng(SEED)
    meta = np.load(os.path.join(O, "meta.npz"), allow_pickle=True)
    D, T, seis = AL.data()
    TF = tfeatures(meta).merge(pd.read_parquet(os.path.join(ENV, "scan.parquet"), columns=["id"] + REF_SCORES), on="id", how="left")
    tcols = [c for c in TF.columns if c != "id"]
    D = D.merge(TF, on="id"); T = T.merge(TF, on="id")
    T = T[T.t < AL.NET].reset_index(drop=True)                     # bridge window
    base = seis + AL.LOC; full = base + tcols
    f, S, Q = T.fire.to_numpy(float), T.S.to_numpy(), T.Q.to_numpy()
    print(f"{len(D)} domain su, {len(T)} training (bridge); template features {tcols}", flush=True)
    oof = {"base": np.zeros(len(T)), "full": np.zeros(len(T))}; folds = []
    for tr, te in GroupKFold(AL.K).split(T, f, T.ym):
        for name, cols in [("base", base), ("full", full)]:
            m = AL.em(T.iloc[tr], f[tr], S[tr], Q[tr], cols); oof[name][te] = m.predict_proba(T.iloc[te][cols])[:, 1]
            if name == "full":
                folds.append(m)
    res = dict(n_domain=len(D), n_train=len(T), template_features=tcols)
    for name in oof:
        m1, m0 = attenuation(oof[name], f, S, Q)
        res[f"atten_{name}"] = dict(m1=round(float(m1), 3), m0=round(float(m0), 3), diff=round(float(m1 - m0), 3))
    hs = S >= 0.5
    res["auc_fire_hiS"] = {k: round(float(roc_auc_score(f[hs], v[hs])), 3) for k, v in oof.items()}
    print("attenuation", res["atten_base"], res["atten_full"], "AUC (S >= 0.5)", res["auc_fire_hiS"], flush=True)
    res["T1"] = bool(res["atten_full"]["diff"] >= 0.25)
    gain = AL.loglik(oof["full"], f, S, Q) - AL.loglik(oof["base"], f, S, Q)
    mcode, mn = pd.factorize(T.ym)
    gb = [np.sum(gain * np.bincount(rng.integers(len(mn), size=len(mn)), minlength=len(mn))[mcode]) for _ in range(NB)]
    res["T2"] = dict(ll_gain=round(float(gain.sum()), 2), ci=np.round(np.percentile(gb, [2.5, 97.5]), 2).tolist())
    res["T2"]["pass"] = bool(res["T2"]["ci"][0] > 0)
    print("T1", res["T1"], "T2", res["T2"], flush=True)

    Zr = D[(D.t < pd.Timestamp("2020-01-01", tz="UTC")) | D.id.isin(T.id)].reset_index(drop=True)
    Zr["era"] = Zr.id.isin(T.id).astype(int); Zr["lb"] = Zr.eb + "|" + Zr.db
    era = np.zeros(len(Zr)); c4 = full
    for tr, te in GroupKFold(AL.K).split(Zr, Zr.era, Zr.ym):
        m = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=150, random_state=SEED).fit(Zr.iloc[tr][c4], Zr.era.iloc[tr])
        era[te] = m.predict_proba(Zr.iloc[te][c4])[:, 1]
    ok = [i for i in Zr.groupby("lb").indices.values() if Zr.era.iloc[i].nunique() == 2 and len(i) >= 200]
    res["T3"] = dict(auc_within_location=round(float(np.average([roc_auc_score(Zr.era.iloc[i], era[i]) for i in ok], weights=[len(i) for i in ok])), 3))
    res["T3"]["pass"] = bool(res["T3"]["auc_within_location"] <= 0.70)
    res["all_pass"] = bool(res["T1"] and res["T2"]["pass"] and res["T3"]["pass"])
    print("T3", res["T3"], "ALL PASS" if res["all_pass"] else "NOT ALL PASS", flush=True)

    # yearly, attenuation-corrected (computed always, read only when all pass)
    m1, m0 = res["atten_full"]["m1"], res["atten_full"]["m0"]
    A = np.array([m.predict_proba(D[full])[:, 1] for m in folds]); D["a"] = A.mean(0)
    w0 = D.pool_w.to_numpy(); ycode, yn = pd.factorize(D.year); dcode, dn = pd.factorize(D.day); yrs = sorted(yn)
    def yearly(a, w):
        s = np.bincount(ycode, w * a, len(yn)) / np.bincount(ycode, w, len(yn)); d = dict(zip(yn, s))
        return (np.array([d[y] for y in yrs]) - m0) / (m1 - m0)
    obs = yearly(D.a.to_numpy(), w0)
    B = np.array([yearly(A[rng.integers(len(folds))], w0 * np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode]) for _ in range(NB)])
    lo, hi = np.percentile(B, [2.5, 97.5], axis=0); sl = lambda v: np.polyfit(yrs, v, 1)[0] * 10
    res["yearly_corrected"] = {int(y): dict(share=round(float(obs[i]), 3), ci=[round(float(lo[i]), 3), round(float(hi[i]), 3)]) for i, y in enumerate(yrs)}
    res["slope_per_decade_corrected"] = dict(v=round(float(sl(obs)), 3), ci=np.round(np.percentile([sl(b) for b in B], [2.5, 97.5]), 3).tolist())
    print("yearly corrected", {y: (v["share"], v["ci"]) for y, v in res["yearly_corrected"].items()}, "\nslope", res["slope_per_decade_corrected"], flush=True)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["sim", "model"]); a = ap.parse_args()
    dict(sim=sim, model=model)[a.step]()
