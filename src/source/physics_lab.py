"""PhD physics lab, E1 + E2 (5 Dec 2026), on the velocity envelope store (env_store.py).

measure    per event and station, from the band envelopes (2-s RMS, 0.5 s; bands 1-2, 2-4, 4-8, 8-16 Hz; broadband
           = root-sum-square of the bands present). Event window: from the first sample > 2x noise going back from the
           broadband peak (searched -30..+300 s) to the last > 2x noise after it.
             snr_db         broadband peak / noise
             dur_q_<b>      seconds above max(1/4 peak, 2x noise) inside the window (b = 24, 48, bb)
             dur_e_<b>      5-95% of the noise-corrected energy (env^2 - noise^2) inside the window
             rise_bb        peak time - window start
             hf_48_24, hf_816_24, lf_12_24   band energy ratios inside the window, dB
             evo_816_24     (8-16 / 2-4 energy ratio after the peak) - (before the peak), dB: spectral evolution
-> W/physics_lab/stations.parquet
decompose  E1, per feature: OLS feature ~ C(event) + C(station) + d_km + snr_db on the point sources, on the
           mass-movement references and on the su; type-II sums of squares -> share of the explained variance from
           event (source), station, distance, SNR. Station terms, distance and SNR slopes from the POINT sources
           (so they hold no mass-movement source signal) -> reduced feature r = f - station term - b_d d - b_s (snr - 30);
           per event: median of r over its stations with SNR >= 15. Repeatability: Spearman of the event value from
           odd vs even distance-ranked stations, raw vs reduced, on the su.
-> W/physics_lab/{terms.csv, events.parquet, decompose.json}
propagate  E2, per event and band (2-4, 4-8, 8-16): the nearest station with SNR >= 20 is the 'source record'; for every
           farther station with SNR >= 10, predict its envelope = near envelope shifted by (d - d0) / BETA, scaled to the
           far peak, plus the far station's noise in quadrature; compare predicted vs observed dur_q and dur_e (far -
           predicted, s). A point source should give ~0; a long or moving source, or extra path scattering, not.
-> W/physics_lab/propagate.parquet, propagate.json
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/physics_lab.py measure|decompose|propagate
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
W = P.W; ES = os.path.join(W, "env_store"); O = os.path.join(W, "physics_lab")
DT, BETA = 0.5, 2.0
BI = {"12": 0, "24": 1, "48": 2, "816": 3}
FEATS = ["dur_q_24", "dur_q_48", "dur_q_bb", "dur_e_24", "dur_e_48", "dur_e_bb", "rise_bb", "hf_48_24", "hf_816_24", "lf_12_24", "evo_816_24"]


def _window(e, nz, t):
    sr = (t >= -30) & (t <= 300) & np.isfinite(e)
    if not sr.any():
        return None
    ip = int(np.argmax(np.where(sr, e, -np.inf))); a, b = ip, ip
    while a > 0 and e[a - 1] > 2 * nz:
        a -= 1
    while b < len(e) - 1 and e[b + 1] > 2 * nz:
        b += 1
    return a, ip, b


def _durs(e, nz, a, b):
    seg = e[a:b + 1]; pk = np.nanmax(seg)
    dq = float(np.sum(seg >= max(0.25 * pk, 2 * nz)) * DT)
    en = np.clip(seg ** 2 - nz ** 2, 0, None); c = np.cumsum(en)
    de = float((np.searchsorted(c, 0.95 * c[-1]) - np.searchsorted(c, 0.05 * c[-1])) * DT) if c[-1] > 0 else np.nan
    return dq, de


def measure_one(eid):
    z = np.load(os.path.join(ES, f"{eid}.npz")); t = z["t"]; out = []
    for i in range(len(z["sta"])):
        E, N = z["env"][i].astype(float), z["noise"][i].astype(float)
        ok = [b for b in range(4) if np.isfinite(N[b]) and N[b] > 0]
        if 1 not in ok:
            continue
        bb = np.sqrt(np.nansum(E[ok] ** 2, 0)); nbb = float(np.sqrt(np.sum(N[ok] ** 2)))
        w = _window(bb, nbb, t)
        if w is None:
            continue
        a, ip, b = w; r = dict(id=eid, sta=str(z["sta"][i]), cha=str(z["cha"][i]), key=f"{z['sta'][i]}.{z['cha'][i]}", d_km=float(z["d_km"][i]),
                                fs=float(z["fs"][i]), snr_db=float(20 * np.log10(bb[ip] / nbb)), rise_bb=float((ip - a) * DT))
        r["dur_q_bb"], r["dur_e_bb"] = _durs(bb, nbb, a, b)
        for nm, k in (("24", 1), ("48", 2)):
            if k in ok:
                r[f"dur_q_{nm}"], r[f"dur_e_{nm}"] = _durs(E[k], N[k], a, b)
        en = lambda k, s, e_: float(np.nansum(E[k][s:e_ + 1] ** 2)) if k in ok else np.nan
        db = lambda x, y: 10 * np.log10(x / y) if x > 0 and y > 0 else np.nan
        r["hf_48_24"] = db(en(2, a, b), en(1, a, b)) if 2 in ok else np.nan
        r["hf_816_24"] = db(en(3, a, b), en(1, a, b)) if 3 in ok else np.nan
        r["lf_12_24"] = db(en(0, a, b), en(1, a, b)) if 0 in ok else np.nan
        if 3 in ok and ip - a >= 4 and b - ip >= 4:
            r["evo_816_24"] = db(en(3, ip, b), en(1, ip, b)) - db(en(3, a, ip), en(1, a, ip))
        out.append(r)
    return out


def measure():
    os.makedirs(O, exist_ok=True)
    E = pd.read_csv(os.path.join(ES, "events.csv")); E = E[[os.path.exists(os.path.join(ES, f"{i}.npz")) for i in E.id]]
    with Pool(24) as p:
        S = pd.DataFrame([x for y in p.map(measure_one, E.id, chunksize=8) for x in y])
    S = S.merge(E[["id", "kind", "group"]], on="id"); S.to_parquet(os.path.join(O, "stations.parquet"), index=False)
    print(S.groupby("kind").id.nunique().to_dict(), len(S), flush=True)


def _anova(d, f):
    import statsmodels.formula.api as smf
    from statsmodels.stats.anova import anova_lm
    m = smf.ols(f"{f} ~ C(id) + C(key) + d_km + snr_db", d).fit(); a = anova_lm(m, typ=2)
    ss_ = a["sum_sq"]; tot = float(((d[f] - d[f].mean()) ** 2).sum())
    return {"source": round(float(ss_["C(id)"] / tot), 3), "station": round(float(ss_["C(key)"] / tot), 3),
            "distance": round(float(ss_["d_km"] / tot), 3), "snr": round(float(ss_["snr_db"] / tot), 3),
            "residual": round(float(ss_["Residual"] / tot), 3), "slope_d": round(float(m.params["d_km"]), 3), "slope_snr": round(float(m.params["snr_db"]), 3)}


def decompose():
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr
    S = pd.read_parquet(os.path.join(O, "stations.parquet")); S = S[S.snr_db >= 10]
    res = dict(anova={}, repeat={}); terms = []
    S["rank"] = S.groupby("id").d_km.rank(method="first")
    for f in FEATS:
        res["anova"][f] = {}
        for kind in ("point", "mm", "su"):
            d = S[(S.kind == kind)].dropna(subset=[f]); n = d.groupby("key").id.nunique(); d = d[d.key.isin(n[n >= 8].index)]
            if d.id.nunique() >= 10:
                res["anova"][f][kind] = _anova(d, f)
        d = S[S.kind == "point"].dropna(subset=[f]); n = d.groupby("key").id.nunique(); d = d[d.key.isin(n[n >= 8].index)]
        m = smf.ols(f"{f} ~ C(id) + C(key, Sum) + d_km + snr_db", d).fit()
        keys = sorted(d.key.unique()); st = {k: float(m.params.get(f"C(key, Sum)[S.{k}]", 0.0)) for k in keys[:-1]}; st[keys[-1]] = -sum(st.values())
        terms += [dict(feat=f, key=k, term=v) for k, v in st.items()]
        S[f + "_r"] = S[f] - S.key.map(st) - m.params["d_km"] * S.d_km - m.params["snr_db"] * (S.snr_db - 30)
        U = S[(S.kind == "su") & (S.snr_db >= 15)]
        rr = {}
        for col in (f, f + "_r"):
            q = U.dropna(subset=[col]); o = q[q["rank"] % 2 == 1].groupby("id")[col].median(); e = q[q["rank"] % 2 == 0].groupby("id")[col].median()
            j = o.index.intersection(e.index)
            rr["raw" if col == f else "reduced"] = round(float(spearmanr(o[j], e[j])[0]), 3) if len(j) > 30 else None
        rr["station_terms_covered"] = round(float(S[f + "_r"].notna().mean()), 2)
        res["repeat"][f] = rr
        print(f, json.dumps(res["anova"][f]), json.dumps(rr), flush=True)
    pd.DataFrame(terms).to_csv(os.path.join(O, "terms.csv"), index=False)
    V = S[S.snr_db >= 15].groupby(["id", "kind", "group"])[[c for c in S.columns if c.endswith("_r")] + FEATS + ["snr_db"]].median().reset_index()
    V["n_sta"] = S[S.snr_db >= 15].groupby("id").size().reindex(V.id).values
    V.to_parquet(os.path.join(O, "events.parquet"), index=False)
    json.dump(res, open(os.path.join(O, "decompose.json"), "w"), indent=1)
    print("DECOMP_DONE", flush=True)


def propagate_one(eid):
    z = np.load(os.path.join(ES, f"{eid}.npz")); t = z["t"]; out = []
    for nm, k in (("24", 1), ("48", 2), ("816", 3)):
        st = []
        for i in range(len(z["sta"])):
            e, nz = z["env"][i][k].astype(float), float(z["noise"][i][k])
            if not (np.isfinite(nz) and nz > 0) or not np.isfinite(e).any():
                continue
            w = _window(e, nz, t)
            if w is None:
                continue
            st.append((float(z["d_km"][i]), i, e, nz, w, 20 * np.log10(e[w[1]] / nz)))
        st = sorted(st)
        near = next((s for s in st if s[5] >= 20), None)
        if near is None:
            continue
        d0, i0, e0, n0, (a0, p0, b0), _ = near
        src = np.nan_to_num(np.clip(e0 ** 2 - n0 ** 2, 0, None))
        for d, i, e, nz, (a, p, b), snr in st:
            if i == i0 or snr < 10 or d <= d0:
                continue
            sh = int(round((d - d0) / BETA / DT)); pr = np.roll(src, sh); pr[:sh] = 0
            pk_o = np.nanmax(e[a:b + 1]) ** 2 - nz ** 2; pr = pr / (pr.max() or 1) * max(pk_o, 0)
            pe = np.sqrt(pr + nz ** 2)
            wp = _window(pe, nz, t)
            if wp is None:
                continue
            dq_o, de_o = _durs(e, nz, a, b); dq_p, de_p = _durs(pe, nz, wp[0], wp[2])
            out.append(dict(id=eid, band=nm, sta=str(z["sta"][i]), near=str(z["sta"][i0]), d0=d0, d_km=d, snr_db=snr,
                            dq_obs=dq_o, dq_pred=dq_p, de_obs=de_o, de_pred=de_p))
    return out


def propagate():
    from scipy.stats import theilslopes
    E = pd.read_csv(os.path.join(ES, "events.csv")); E = E[[os.path.exists(os.path.join(ES, f"{i}.npz")) for i in E.id]]
    with Pool(24) as p:
        R = pd.DataFrame([x for y in p.map(propagate_one, E.id, chunksize=8) for x in y])
    R = R.merge(E[["id", "kind", "group"]], on="id")
    R["ddq"] = R.dq_obs - R.dq_pred; R["dde"] = R.de_obs - R.de_pred
    R.to_parquet(os.path.join(O, "propagate.parquet"), index=False)
    res = {}
    for (g, b), d in R.groupby(["group", "band"]):
        if d.id.nunique() < 4:
            continue
        res[f"{g}|{b}"] = dict(n_ev=int(d.id.nunique()), n=len(d), ddq_median=round(float(d.ddq.median()), 2), dde_median=round(float(d.dde.median()), 2),
                               ddq_slope_per_km=round(float(theilslopes(d.ddq, d.d_km - d.d0)[0]), 3),
                               dde_slope_per_km=round(float(theilslopes(d.dde, d.d_km - d.d0)[0]), 3),
                               dq_obs_median=round(float(d.dq_obs.median()), 1))
        print(g, b, res[f"{g}|{b}"], flush=True)
    json.dump(res, open(os.path.join(O, "propagate.json"), "w"), indent=1)
    print("PROP_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["measure", "decompose", "propagate"]); a = ap.parse_args()
    dict(measure=measure, decompose=decompose, propagate=propagate)[a.step]()
