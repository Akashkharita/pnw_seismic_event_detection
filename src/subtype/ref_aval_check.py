"""Decisive check for C145: do the known Rainier avalanches score high when measured exactly like the catalog sample? (11 Dec 2026)

The C144/C145 score was built from the catalog sample and ERA5 only; no reference event was used. Here every Rainier
reference in the gallery (snow avalanche, rockfall, ice fall; ESEC, flow log, NPS) is matched to its catalog_v3 event
(largest M within +-3 min of the reference time), fetched like the sample (feasibility.fetch_one, 12-min window, the
same v3 station list), and run through env_store.one -> physics_lab.measure_one -> physics_catalog.reduce/event_table.
Then:
  ex      excess duration from the catalog OLS (spline M, spline distance, SNR, n_sta), fitted on the sample, predicted
          for the refs; percentile among sample su
  P       storm-avalanche probability from aval_score (logistic fitted on all of the stratum vs no-new-snow, ex<0 pi
          anchor), defined only for winter refs in the light / fresh strata; percentile among sample su of that stratum
  AUC     snow avalanche vs rock + ice fall on ex (all seasons) and on ex within winter

  ~/miniconda3/envs/surface/bin/python src/subtype/ref_aval_check.py
Out: /data/wsd01/ak287/subtype/ref_aval/{env/, wave_multi/, refs.parquet, summary.txt}
"""
import os, sys, json, warnings
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "source"))
sys.path.insert(0, os.path.join(HERE, "..", "cluster"))
os.environ.setdefault("PS_OUT", "/data/wsd01/ak287/source/epoch")
import feasibility as F                                        # noqa: E402
import eq_control as EC                                        # noqa: E402
import env_store as ES                                         # noqa: E402
import physics_lab as PL                                       # noqa: E402
import physics_catalog as PCAT                                 # noqa: E402
import aval_score as AS                                        # noqa: E402
from eq_more import V3_STATIONS                                # noqa: E402
from decay_shape import auc                                    # noqa: E402

O = "/data/wsd01/ak287/subtype/ref_aval"; ENV = os.path.join(O, "env"); WM = os.path.join(O, "wave_multi")
GAL = os.path.join(HERE, "..", "..", "dashboard", "ref_gallery", "data.js")
GROUPS = ["snow avalanche", "rockfall", "ice fall"]


def refs():
    E = pd.DataFrame(json.loads(open(GAL).read()[len("window.REF="):-1])["events"])
    R = E[(E.region == "Rainier") & E.group.isin(GROUPS)][["id", "group", "t_utc", "source"]].rename(columns={"id": "ref"})
    R["t_ref"] = pd.to_datetime(R.t_utc, utc=True)
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "label", "M", "tier", "n_sta", "lat", "lon"])
    c["t"] = pd.to_datetime(c.onset_utc, utc=True)
    rows = []
    for r in R.itertuples():
        z = c[(c.t > r.t_ref - pd.Timedelta(minutes=3)) & (c.t < r.t_ref + pd.Timedelta(minutes=3)) & c.M.notna()]
        if len(z):
            b = z.loc[z.M.idxmax()]
            rows.append(dict(ref=r.ref, group=r.group, source=r.source, id="ref_" + r.ref, cat_id="v2_" + str(b.event_id), t=b.t,
                             M=b.M, cat_label=b.label, tier=b.tier, lat=b.lat, lon=b.lon, dt_s=(b.t - r.t_ref).total_seconds()))
        else:
            rows.append(dict(ref=r.ref, group=r.group, source=r.source, id="ref_" + r.ref, t=r.t_ref))
    return pd.DataFrame(rows)


def _fetch(r):
    try:
        return F.fetch_one(dict(r, lat=r["lat"], lon=r["lon"]), _S, sub="wave_multi")
    except Exception as ex:
        return "error " + repr(ex)[:120]


def _init(sem):
    global _S
    F.init_worker(sem); _S = F.stations(); _S = _S[_S.ns.isin(V3_STATIONS)]


def _m(eid):
    PL.ES = ENV
    try:
        return PL.measure_one(eid)
    except Exception:
        return []


def measure(R):
    import moving_source as MS
    S = R.dropna(subset=["M", "lat", "lon"]).copy(); S["t0"] = S.t; S["t1"] = S.t
    F.W = O; os.makedirs(WM, exist_ok=True); os.makedirs(ENV, exist_ok=True)
    with Pool(4, _init, (Semaphore(4),)) as p:
        for s in p.imap_unordered(_fetch, S.to_dict("records")):
            if str(s).startswith("error"):
                print(s, flush=True)
    H = MS.dem(); S = S[[os.path.exists(os.path.join(WM, f"{i}.npz")) for i in S.id]].copy()
    S["elev"] = [MS.elev(H, a, b) for a, b in zip(S.lat, S.lon)]
    E = S.assign(kind=S.group, cls=S.group, source="ref", n_sta=8, snr3=np.nan)[["id", "kind", "cls", "group", "lat", "lon", "t0", "source", "elev", "n_sta", "snr3"]]
    E.to_csv(os.path.join(ENV, "events.csv"), index=False)
    with Pool(8, initializer=ES._init, initargs=(ENV, WM)) as p:
        list(p.imap_unordered(ES.one, E.to_dict("records")))
    ids = [i for i in E.id if os.path.exists(os.path.join(ENV, f"{i}.npz"))]
    with Pool(8) as p:
        T = pd.DataFrame([r for rows in p.map(_m, ids) for r in rows])
    T = PCAT.reduce(T, PCAT.point_fits()); T["approach_km"] = np.nan
    V = PCAT.event_table(T)
    V = V.merge(S[["id", "elev"]], on="id")
    V["surf_elev_km"] = V.elev / 1000.0 if V.elev.median() > 100 else V.elev
    return V


def main():
    os.makedirs(O, exist_ok=True); out = []
    R = refs()
    out.append(f"{len(R)} Rainier refs {R.group.value_counts().to_dict()}; matched to catalog_v3: {R.M.notna().sum()} "
               f"(median |dt| {R.dt_s.abs().median():.0f} s); catalog labels {R.cat_label.value_counts().to_dict()}")
    V = measure(R).merge(R, on="id")
    V["d_summit_km"] = 111.2 * np.hypot(V.lat - EC.SUMMIT[0], (V.lon - EC.SUMMIT[1]) * np.cos(np.radians(EC.SUMMIT[0])))
    V = V.dropna(subset=["dur_e_bb_r"]); V = V[V.dur_e_bb_r > 0]; V["ld"] = np.log10(V.dur_e_bb_r)
    out.append(f"measured with >= 3 stations SNR >= 15: {len(V)} {V.group.value_counts().to_dict()}")
    # catalog model on the sample, predicted for the refs
    P, q = AS.events()
    f = smf.ols("ld ~ bs(M, df=5, lower_bound=-2, upper_bound=3.5) + bs(d_summit_km, df=4, lower_bound=0, upper_bound=40) + snr_db + C(n_sta)",
                P.assign(M=P.M.clip(-1.99, 3.49), d_summit_km=P.d_summit_km.clip(0, 39.9))).fit()
    V["ex"] = V.ld - f.predict(V.assign(M=V.M.clip(-1.99, 3.49), d_summit_km=V.d_summit_km.clip(0, 39.9), n_sta=V.n_sta.clip(3, P.n_sta.max())))
    V["ex_pct"] = [(P.ex < x).mean() for x in V.ex]
    V = EC.tag(V, "t", *EC.snow72())
    loc = pd.to_datetime(V.t, utc=True).dt.tz_convert("America/Los_Angeles"); win = loc.dt.month.isin([11, 12, 1, 2, 3, 4]).to_numpy()
    V["g"] = np.where(~win, "summer", np.where((V.snow72 > 0) & (V.snow72 < q), "light", V.g))
    # P(aval): stratum model fitted on all sample events
    V["p_aval"] = np.where(V.g == "none", 0.0, np.nan); V["p_pct"] = np.nan
    for grp in ["fresh", "light"]:
        D = P[P.g.isin([grp, "none"])].copy(); D["y"] = (D.g == grp).astype(int)
        D["exc"] = D.ex.clip(-1.49, 1.49); D["elc"] = D.surf_elev_km.clip(0.31, 4.49)
        m = smf.logit(AS.FORM, D).fit(disp=0); nf, nn = D.y.sum(), (1 - D.y).sum()
        a = D[D.ex < 0]; omp = ((a.y == 1).sum() / nf) / ((a.y == 0).sum() / nn)
        pa = lambda Z: (1 - omp * (1 - m.predict(Z)) / m.predict(Z) * nf / nn).clip(0, 1)
        base = pa(D[D.y == 1])
        k = V.g == grp
        if k.any():
            Z = V[k].assign(exc=V[k].ex.clip(-1.49, 1.49), elc=V[k].surf_elev_km.clip(0.31, 4.49))
            V.loc[k, "p_aval"] = pa(Z).values; V.loc[k, "p_pct"] = [(base < x).mean() for x in V.loc[k, "p_aval"]]
    cols = ["ref", "group", "source", "t", "M", "cat_label", "n_sta", "snr_db", "dur_e_bb_r", "ex", "ex_pct", "g", "snow72", "p_aval", "p_pct"]
    out.append("\n" + V.sort_values(["group", "t"])[cols].round(2).to_string(index=False))
    av, rk = V.group == "snow avalanche", V.group != "snow avalanche"
    out.append(f"\nex: snow avalanche median {V[av].ex.median():+.2f} (pct {V[av].ex_pct.median():.2f}, tail>0.2 {(V[av].ex > 0.2).mean():.0%}) "
               f"vs rock+ice {V[rk].ex.median():+.2f} (pct {V[rk].ex_pct.median():.2f}, tail {(V[rk].ex > 0.2).mean():.0%}); "
               f"AUC aval > rock/ice {auc(V[av].ex.values, V[rk].ex.values)[0]:.2f} (n {av.sum()} / {rk.sum()})")
    w = V[win]
    if (w.group == "snow avalanche").any() and (w.group != "snow avalanche").any():
        out.append(f"winter only: AUC on ex {auc(w[w.group == 'snow avalanche'].ex.values, w[w.group != 'snow avalanche'].ex.values)[0]:.2f} "
                   f"(n {(w.group == 'snow avalanche').sum()} / {(w.group != 'snow avalanche').sum()})")
    s = V[av & V.p_aval.notna()]
    out.append(f"P(aval) for winter avalanche refs in scored strata: n {len(s)}, median P {s.p_aval.median():.2f}, "
               f"median percentile within its stratum {s.p_pct.median():.2f}, P > 0.5: {(s.p_aval > 0.5).sum()}/{len(s)}")
    V.to_parquet(os.path.join(O, "refs.parquet"))
    open(os.path.join(O, "summary.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out)); print("REF_AVAL_DONE")


if __name__ == "__main__":
    main()
