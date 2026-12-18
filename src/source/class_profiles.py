"""What do we know about each kind of surface event? Class-weighted profiles of the su sample (8 Dec 2026).

Goal (user): "most rockfalls cluster on this side, in this season, around this size; same for avalanches and quakes/LF".
Per-event labels leave most su 'uncertain' (C116, C124), so each class is described by weighting every event with its
class probability (no hard label needed). The theory_label probabilities were fitted with balanced classes (equal priors),
so they are first corrected to the catalog's own class mix by prior-shift EM (Saerens et al. 2002):
  pi <- mean( pi*LR / (pi*LR + 1 - pi) ),  LR = p_bal / (1 - p_bal);  posterior q = pi*LR / (pi*LR + 1 - pi)
  step 1  MM vs quake-like on every su (rise_bb_r);  step 2 fall vs avalanche among MM, only where the P gates pass (C124);
  quake-like split into summit LF vs icequake with physics_catalog p_I (balanced, reference-trained; C-ref 'icequake|LF').
Validation of the share estimate (before any profile is read):
  V1 Wes Oct-Nov 2026 labels (known mix, independent): step-1 refit on per-station rise exactly as wes_blind; EM share of
     MM vs Wes's own share of su + rs + av (quake = eq + lf + iq + lp)
  V2 ESEC Cascades + Alps (all mass movements): EM MM share should be near 1
  V3 ESEC Cascades falls + avalanches inside the P gates: EM fall share vs the true one
Uncertainty: 200 bootstrap refits of each step on resampled references (as theory_label), EM rerun each time; event
bootstrap for profile contrasts.
Profiles (weights = posterior class probability; counts also x pool/sample year weights, funnel.json, because the sample
was capped at 2,500 su per year):
  where  located su (loc_ok, spread < 1.5 km): sector shares, elevation, distance from summit, weighted 2-D density
  when   month, local hour, year (share of the class each year; weighted count per year, network caveat C55)
  size   catalog M; duration
  weather ERA5 percentiles at the event (tmax24_p, rain72_p, snow72_p, wind24_p), after_new_snow, storm_now
  heard  infrasound fire rate where the arrays were sensitive (sens >= 0.5)
  ~/miniconda3/envs/surface/bin/python src/source/class_profiles.py
Out: W/audit/class_profiles/{events.parquet, result.json}
"""
import os, sys, json, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/class_profiles"; NB = 200
FUNNEL = "/data/wsd01/ak287/cluster_v3/funnel.json"


def em_prior(p, it=500):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); p = p[np.isfinite(p)]; lr = p / (1 - p); pi = 0.5
    for _ in range(it):
        q = pi * lr / (pi * lr + 1 - pi); new = float(q.mean())
        if abs(new - pi) < 1e-7:
            break
        pi = new
    return pi


def post(p, pi):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); lr = p / (1 - p); return pi * lr / (pi * lr + 1 - pi)


def ci(v):
    v = np.asarray(v, float); v = v[np.isfinite(v)]
    return [round(float(np.percentile(v, 5)), 3), round(float(np.percentile(v, 95)), 3)] if len(v) else None


def validate():
    import wes_blind as WB, theory_label as TL
    res = {}
    REF = TL.REF
    Rr = pd.read_csv(f"{W}/env_store/events.csv"); Rr = Rr[Rr.group.isin(REF)].assign(c=lambda x: x.group.map(REF))[["id", "c"]]
    R = WB._ev(pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet").reset_index(drop=True)).merge(Rr, on="id")
    lr_ref = np.log10(R.rise.values); y = (R.c != "quake").astype(int).values
    # V1 Wes
    E = pd.read_csv(f"{W}/audit/wes_blind/events.csv"); E["cls"] = E.label.map(WB.WES).fillna("other")
    X = WB._ev(pd.read_parquet(f"{W}/audit/wes_blind/pn_wide_stations.parquet").reset_index(drop=True)).merge(E, on="id")
    X = X[X.cls != "other"]; truth = float(X.cls.isin(["su", "rs", "av"]).mean())
    # V2 ESEC (all mass movements)
    Z = pd.concat([WB._ev(pd.read_parquet(f"{W}/audit/{d}/pn_wide_stations.parquet").reset_index(drop=True)) for d in ("esec_world", "esec_alps")])
    rng = np.random.default_rng(1); est_w, est_z = [], []
    m = TL._fit(lr_ref, y); res_point = (em_prior(m.predict_proba(np.log10(X.rise.values).reshape(-1, 1))[:, 1]),
                                         em_prior(m.predict_proba(np.log10(Z.rise.values).reshape(-1, 1))[:, 1]))
    for _ in range(NB):
        i = rng.integers(0, len(y), len(y))
        if len(set(y[i])) < 2:
            continue
        mb = TL._fit(lr_ref[i], y[i])
        est_w.append(em_prior(mb.predict_proba(np.log10(X.rise.values).reshape(-1, 1))[:, 1]))
        est_z.append(em_prior(mb.predict_proba(np.log10(Z.rise.values).reshape(-1, 1))[:, 1]))
    naive = float((m.predict_proba(np.log10(X.rise.values).reshape(-1, 1))[:, 1] >= 0.5).mean())
    res["V1_wes_MM_share"] = dict(truth=round(truth, 3), em=round(res_point[0], 3), em_ci90=ci(est_w), naive_label_share=round(naive, 3), n=int(len(X)),
                                  note="step 1 refit on per-station rise (rise_bb_r does not exist for 2026)")
    res["V2_esec_MM_share"] = dict(truth=1.0, em=round(res_point[1], 3), em_ci90=ci(est_z), n=int(len(Z)))
    # V3 ESEC Cascades falls + avalanches inside the P gates (step 2 as in theory_label)
    F = TL._refs(); F = F[F.c.isin(["fall", "avalanche"]) & (F.snr_old >= TL.SNR_P)].dropna(subset=["p_wide"]); ya = (F.c == "avalanche").astype(int).values
    C = pd.read_csv(f"{W}/audit/esec_world/events_feat.csv"); S = pd.read_csv(f"{W}/audit/size_test/events.csv")[["id", "size", "d_near"]]
    C = C.merge(S, on="id", how="left"); g = C[C.cls.isin(["fall", "avalanche"]) & (C.snr >= TL.SNR_P) & (C.d_near <= TL.D_MAX) & (C["size"] >= TL.SIZE_MIN)]
    if len(g) >= 3:
        m2 = TL._fit(F.p_wide.values, ya); pa = m2.predict_proba(g.P.values.reshape(-1, 1))[:, 1]
        res["V3_esec_gated_aval_share"] = dict(truth=round(float((g.cls == "avalanche").mean()), 3), em=round(em_prior(pa), 3), n=int(len(g)))
    else:
        res["V3_esec_gated_aval_share"] = dict(n=int(len(g)), note="too few ESEC events inside the gates")
    return res


def main():
    import theory_label as TL
    os.makedirs(O, exist_ok=True)
    res = dict(validation=validate()); print(json.dumps(res, indent=1), flush=True)
    L = pd.read_parquet(f"{W}/audit/theory_labels/labels.parquet")
    C = pd.read_parquet(f"{W}/catalog_columns.parquet", columns=["id", "t", "lat", "lon", "loc_ok", "loc_spread_km", "surf_elev_km", "d_summit_km", "sector",
                                                                  "tmax24_p", "rain72_p", "snow72_p", "wind24_p", "after_new_snow", "storm_now"])
    Pc = pd.read_parquet(f"{W}/physics_catalog/events.parquet", columns=["id", "p_I", "dur_e_bb_r", "t"]).rename(columns={"t": "t_pc"})
    D = L.merge(C, on="id", how="left").merge(Pc, on="id", how="left")
    t = pd.to_datetime(D.t.fillna(D.t_pc), utc=True); D["hour_local"] = t.dt.tz_convert("America/Los_Angeles").dt.hour
    fn = json.load(open(FUNNEL))["pool_by_year"]; ny = D.year.value_counts()
    D["w_year"] = D.year.map(lambda y: fn[str(int(y))] / ny[y])
    # step 1 EM on the catalog + bootstrap over reference refits
    R = TL._refs(); lr = np.log10(R.rise_bb_r.clip(lower=0.5)).values; ymm = (R.c != "quake").astype(int).values
    xs = np.log10(D.rise_bb_r.clip(lower=0.5)).values.reshape(-1, 1)
    pi1 = em_prior(D.p_mm); rng = np.random.default_rng(0); B1 = []
    for _ in range(NB):
        i = rng.integers(0, len(lr), len(lr))
        if len(set(ymm[i])) == 2:
            B1.append(em_prior(TL._fit(lr[i], ymm[i]).predict_proba(xs)[:, 1]))
    D["q_mm"] = post(D.p_mm, pi1); D["q_quake"] = 1 - D.q_mm
    # step 2 EM inside the gates
    G = D.P_gate == "ok"; F = R[R.c.isin(["fall", "avalanche"]) & (R.snr_old >= TL.SNR_P)].dropna(subset=["p_wide"]); ya = (F.c == "avalanche").astype(int).values
    pa_bal = D.loc[G, "p_aval_mm"].values; w_mm = D.loc[G, "q_mm"].values
    def em_w(p, w, it=500):
        p = np.clip(p, 1e-6, 1 - 1e-6); lrr = p / (1 - p); pi = 0.5
        for _ in range(it):
            q = pi * lrr / (pi * lrr + 1 - pi); new = float((w * q).sum() / w.sum())
            if abs(new - pi) < 1e-7:
                break
            pi = new
        return pi
    pi2 = em_w(pa_bal, w_mm); B2 = []
    for _ in range(NB):
        j = rng.integers(0, len(ya), len(ya))
        if len(set(ya[j])) == 2:
            B2.append(em_w(TL._fit(F.p_wide.values[j], ya[j]).predict_proba(D.loc[G, "P"].values.reshape(-1, 1))[:, 1], w_mm))
    D["q_aval_given_mm"] = np.nan; D.loc[G, "q_aval_given_mm"] = post(pa_bal, pi2)
    D["q_fall"] = np.where(G, D.q_mm * (1 - D.q_aval_given_mm), np.nan); D["q_avalanche"] = np.where(G, D.q_mm * D.q_aval_given_mm, np.nan)
    # quake-like subtypes (p_I = summit LF vs icequake, balanced)
    qI = D.p_I.notna(); pi3 = em_prior(D.loc[qI, "p_I"].values * 1.0) if qI.any() else np.nan
    D["q_LF_given_quake"] = np.where(qI, post(D.p_I.fillna(0.5), pi3), np.nan)
    D["q_LF"] = D.q_quake * D.q_LF_given_quake; D["q_icequake"] = D.q_quake * (1 - D.q_LF_given_quake)
    res["shares"] = dict(
        n=int(len(D)), MM=dict(est=round(pi1, 3), ci90=ci(B1), balanced_label_share=round(float((D.p_mm >= 0.5).mean()), 3)),
        quake_like=dict(est=round(1 - pi1, 3), ci90=ci(1 - np.array(B1))),
        aval_among_gated_MM=dict(est=round(pi2, 3), ci90=ci(B2), n_gated=int(G.sum()), mm_weight=round(float(w_mm.sum()), 1)),
        fall_among_gated_MM=dict(est=round(1 - pi2, 3), ci90=ci(1 - np.array(B2))),
        LF_among_quake_like=dict(est=round(float(pi3), 3), n=int(qI.sum()), note="p_I physics_catalog, no bootstrap"),
        pool_weighted_MM_count=round(float((D.q_mm * D.w_year).sum())), pool_total=int(D.w_year.sum().round()))
    # profiles
    classes = {"quake-like": D.q_quake, "summit LF": D.q_LF, "icequake": D.q_icequake, "mass movement (all)": D.q_mm,
               "rock/ice fall (gated)": D.q_fall, "snow avalanche (gated)": D.q_avalanche}
    loc = D.loc_ok.fillna(False).astype(bool) & (D.loc_spread_km < 1.5)

    def wmed(x, w):
        o = np.argsort(x); x, w = np.asarray(x)[o], np.asarray(w)[o]; c = np.cumsum(w); return float(x[np.searchsorted(c, c[-1] / 2)])

    def prof(w, base):
        ok = w.notna() & (w > 0); w = w[ok].values; d = D[ok]; b = base[ok].values if base is not None else None
        out = dict(weight_sum=round(float(w.sum()), 1))
        m = d.month.values; out["month_share"] = {int(k): round(float(w[m == k].sum() / w.sum()), 3) for k in range(1, 13)}
        h = d.hour_local.values; out["hour_share_local"] = {int(k): round(float(w[h == k].sum() / w.sum()), 3) for k in range(24)}
        yr = d.year.values; out["year_weighted_count"] = {int(k): round(float((w * d.w_year.values)[yr == k].sum()), 1) for k in sorted(set(yr))}
        out["year_share_of_su"] = {int(k): round(float(w[yr == k].sum() / (yr == k).sum()), 3) for k in sorted(set(yr))}
        mm = d.M.notna().values; out["M_median"] = round(wmed(d.M.values[mm], w[mm]), 2) if mm.any() else None
        out["M_quantiles"] = [round(float(np.quantile(np.repeat(d.M.values[mm], 1), q)), 2) for q in (.1, .5, .9)] if mm.any() else None
        du = d.dur_e_bb_r.notna().values; out["dur_median_s"] = round(wmed(d.dur_e_bb_r.values[du], w[du]), 1) if du.any() else None
        lo = loc[ok].values; out["n_eff_located"] = round(float(w[lo].sum()), 1)
        if lo.any():
            s = d.sector.values[lo]; out["sector_share"] = {str(k): round(float(w[lo][s == k].sum() / w[lo].sum()), 3) for k in pd.unique(s)}
            out["elev_km_median"] = round(wmed(d.surf_elev_km.values[lo], w[lo]), 2); out["d_summit_km_median"] = round(wmed(d.d_summit_km.values[lo], w[lo]), 2)
        for c in ("tmax24_p", "rain72_p", "snow72_p", "wind24_p"):
            v = d[c].notna().values; out[c + "_mean"] = round(float(np.average(d[c].values[v], weights=w[v])), 3) if v.any() else None
        for c in ("after_new_snow", "storm_now"):
            v = d[c].notna().values; out[c + "_rate"] = round(float(np.average(d[c].values[v].astype(float), weights=w[v])), 3) if v.any() else None
        s = (d.sens >= 0.5).values; out["heard_rate"] = round(float(np.average(d.fire.values[s].astype(float), weights=w[s])), 3) if s.any() else None
        return out
    res["profiles"] = {k: prof(v, None) for k, v in classes.items()}
    res["profiles"]["all su (baseline)"] = prof(pd.Series(1.0, index=D.index), None)
    res["profiles"]["gated MM (selection check)"] = prof(D.q_mm.where(G), None)
    # event-bootstrap CIs for key contrasts (winter share, summer share, heard rate, sector) of the main classes
    win = D.month.isin([11, 12, 1, 2, 3, 4]).values; B = {k: [] for k in ("fall", "aval", "quake", "mm")}
    for _ in range(NB):
        i = rng.integers(0, len(D), len(D)); d = D.iloc[i]; wi = win[i]
        for k, col in (("fall", "q_fall"), ("aval", "q_avalanche"), ("quake", "q_quake"), ("mm", "q_mm")):
            w = d[col].fillna(0).values; B[k].append(float((w * wi).sum() / w.sum()) if w.sum() > 0 else np.nan)
    res["winter_share_ci90"] = {k: ci(v) for k, v in B.items()}
    D.to_parquet(f"{O}/events.parquet", index=False)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print(json.dumps({k: v for k, v in res.items() if k != "profiles"}, indent=1, default=str))


if __name__ == "__main__":
    main()
