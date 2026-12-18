"""Falls vs avalanches on curated labels only (ESEC + NPS), seismic features and infrasound (7 Dec 2026).

Why: the flow-log labels are an analyst's notes, mostly written from infrasound, so a fall-vs-avalanche infrasound test on
them can be circular; and the earlier 'heard' rule (infra_fstat: arrival within +-10 s of seismic peak + d / 340 m/s on
>= 1 array, plus the 1-sensor peak rule) may miss long, emergent avalanche infrasound.
  beam   (infrapy env) for every reference with infrasound waveforms (infra_scan/fstat/wave), the same Bartlett beam as
         infra_fstat (1-10 Hz, 5 s windows every 1 s, threshold from the pre-event noise at p 0.01), but the whole
         window series is kept: time, back azimuth, trace velocity, F, threshold, site-to-source azimuth, distance
         -> W/audit/esec_nps/beam/<id>.npz
  test   (surface env)
         seismic   ESEC + NPS rock and ice falls vs snow avalanches (Nisqually 2011 and debris flows reported apart):
                   single-feature AUC (episode bootstrap CI, permutation p), leave-one-out logistic on timing (3) and
                   all 7 corrected features with permutation p, and the winter flag alone
         infra     per array: seconds of beam windows above threshold, from within 30 deg of the source direction, at
                   280-450 m/s, in a wide window (expected arrival - 20 s .. + 150 s); an array 'sees' the event with
                   >= 3 such seconds. Nulls: the opposite direction (+180 deg) in the same window, and the source
                   direction in the pre-event noise window (-115 .. -20 s). Per event: arrays seeing it / arrays present,
                   best F / threshold. Groups: ESEC + NPS falls and avalanches, all references by group (calibration:
                   icequakes and summit LF should be mostly silent), flow-log events shown apart
  ~/miniconda3/envs/infrapy/bin/python src/source/esec_nps_sep.py beam
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/esec_nps_sep.py test
Out: W/audit/esec_nps/{beam/, infra_events.csv, seismic.csv, result.json}
"""
import os, sys, json, argparse, warnings
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/esec_nps"; FS = "/data/wsd01/ak287/subtype/infra_scan/fstat"
FE = ["dur_q_24_r", "dur_e_bb_r", "rise_bb_r", "hf_48_24_r", "hf_816_24_r", "lf_12_24_r", "evo_816_24_r"]
FALL, AVAL = ["rockfall", "ice fall"], ["snow avalanche"]
WIDE, NOISE, BAZ_TOL, MIN_S = (-20.0, 150.0), (-115.0, -20.0), 30.0, 3


# ---------------------------------------------------------------- beam (infrapy env)
def _beam_series(r):
    import obspy
    from infrapy.detection import beam
    import infra_fstat as IF
    warnings.filterwarnings("ignore")
    out_p = os.path.join(O, "beam", f"{r['id']}.npz")
    if os.path.exists(out_p):
        return r["id"]
    p = os.path.join(FS, "wave", f"{r['id']}.npz")
    if not os.path.exists(p):
        np.savez(out_p, sta=np.array([])); return r["id"]
    sites = np.load(p, allow_pickle=True)["sites"].item(); keep = {}
    baz_vals, vel_vals = np.arange(-180.0, 180.0, 4.0), np.array([300.0, 320, 340, 360, 380, 400, 450, 500])
    for sta, s in sites.items():
        st = obspy.Stream()
        for k, x in enumerate(s["x"][:IF.MAX_EL]):
            st.append(obspy.Trace(x.astype(np.float64), header=dict(network="CC", station=sta, location=f"{k:02d}", channel="BDF",
                                                                   sampling_rate=s["fs"], starttime=obspy.UTCDateTime(0))))
        ll = [list(v) for v in s["ll"][:IF.MAX_EL]]; n_el = len(ll)
        st.detrend("demean").filter("bandpass", freqmin=IF.BAND[0], freqmax=min(IF.BAND[1], 0.45 * s["fs"]), corners=4, zerophase=True)
        try:
            times, peaks = beam.run_fk(st, ll, IF.BAND, IF.WIN_S, IF.SUB_S, IF.STEP_S, "bartlett", baz_vals, vel_vals, None, 1, 1, verbose=False)
        except Exception:
            continue
        tc = (times - np.datetime64("1970-01-01T00:00:00")).astype("timedelta64[ms]").astype(float) / 1000 - IF.PRE
        noise = peaks[:, 2][(tc >= -115) & (tc < -20)]
        if len(noise) < 20:
            continue
        thr = float(beam.calc_det_thresh(noise, IF.P_VAL, IF.WIN_S * (IF.BAND[1] - IF.BAND[0]), n_el))
        keep[sta] = dict(t=tc.astype(np.float32), baz=peaks[:, 0].astype(np.float32), vel=peaks[:, 1].astype(np.float32), F=peaks[:, 2].astype(np.float32),
                         thr=thr, true_baz=float(IF._baz(s["lat"], s["lon"], r["lat"], r["lon"])), d=float(s["d"]), n_el=n_el)
    np.savez(out_p + ".tmp.npz", sta=np.array(list(keep)), data=np.array([keep], dtype=object)); os.replace(out_p + ".tmp.npz", out_p)
    return r["id"]


def run_beam():
    from multiprocessing import Pool, TimeoutError as TO
    os.makedirs(os.path.join(O, "beam"), exist_ok=True)
    E = pd.read_csv(os.path.join(FS, "events.csv")); E = E[E.kind == "ref"]
    with Pool(16, maxtasksperchild=10) as pool:
        jobs = [pool.apply_async(_beam_series, (r,)) for r in E.to_dict("records")]
        for i, j in enumerate(jobs):
            try:
                j.get(timeout=1800)
            except TO:
                print("timeout", E.id.iloc[i], flush=True)
    for r in E.to_dict("records"):                                   # serial redo of anything the pool lost
        if not os.path.exists(os.path.join(O, "beam", f"{r['id']}.npz")):
            _beam_series(r)
    print("BEAM_DONE", len(E), flush=True)


# ---------------------------------------------------------------- test (surface env)
def infra_event(eid, s_t):
    p = os.path.join(O, "beam", f"{eid}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    if len(z["sta"]) == 0:
        return None
    D = z["data"][0]; rows = []
    for sta, a in D.items():
        exp = s_t + a["d"] / 0.34
        ok_v = (a["vel"] >= 280) & (a["vel"] <= 450); above = a["F"] > a["thr"]
        dz = lambda b: np.abs((a["baz"] - b + 180) % 360 - 180) <= BAZ_TOL
        inw = (a["t"] >= exp + WIDE[0]) & (a["t"] <= exp + WIDE[1]); inn = (a["t"] >= NOISE[0]) & (a["t"] < NOISE[1])
        sec = lambda m: float(m.sum())                                # 1 s step
        src = above & ok_v & dz(a["true_baz"]); opp = above & ok_v & dz(a["true_baz"] + 180)
        rows.append(dict(sta=sta, d=a["d"], s_src=sec(src & inw), s_opp=sec(opp & inw), s_noise=sec(src & inn) * (WIDE[1] - WIDE[0]) / (NOISE[1] - NOISE[0]),
                         fmax=float(np.max(np.where(src & inw, a["F"] / a["thr"], 0))) if (src & inw).any() else 0.0,
                         lag=float(a["t"][src & inw][0] - exp) if (src & inw).any() else np.nan))
    S = pd.DataFrame(rows)
    return dict(n_arr=len(S), n_arr_15=int((S.d <= 15).sum()), see=int((S.s_src >= MIN_S).sum()), see_opp=int((S.s_opp >= MIN_S).sum()),
                see_noise=int((S.s_noise >= MIN_S).sum()), see_15=int(((S.s_src >= MIN_S) & (S.d <= 15)).sum()),
                frac=float((S.s_src >= MIN_S).mean()), frac_opp=float((S.s_opp >= MIN_S).mean()), frac_noise=float((S.s_noise >= MIN_S).mean()),
                best_s=float(S.s_src.max()), best_F=float(S.fmax.max()), lag_med=float(S.lag.median()) if S.lag.notna().any() else np.nan,
                seen_by=",".join(S.sta[S.s_src >= MIN_S]))


def auc(y, s):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s)) if len(set(y)) == 2 else np.nan


def test():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    rng = np.random.default_rng(0); res = {}
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet"); Ev = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "t0", "source"])
    R = R.merge(Ev, on="id", how="left"); t = pd.to_datetime(R.t0, utc=True, format="ISO8601")
    R["month"] = t.dt.month; R["winter"] = R.month.isin([11, 12, 1, 2, 3, 4]).astype(int); R["date"] = t.dt.strftime("%Y-%m-%d")
    # seismic, ESEC + NPS
    C = R[R.source.isin(["ESEC", "NPS"]) & R.group.isin(FALL + AVAL)].copy(); C["aval"] = C.group.isin(AVAL).astype(int); C = C.reset_index(drop=True)
    C[["id", "group", "source", "date", "month", "winter"] + FE].round(2).to_csv(f"{O}/seismic.csv", index=False)
    y = C.aval.values; ep = C.group + "|" + C.date
    res["seismic_n"] = C.groupby(["group", "source"]).size().astype(int).to_dict(); res["seismic_n"] = {f"{a}|{b}": v for (a, b), v in res["seismic_n"].items()}
    res["season_table"] = pd.crosstab(C.group, C.winter).to_dict(orient="index")
    single = {}
    for f in FE:
        a = auc(y, C[f].values); eps = ep.unique(); idx = {e: np.where(ep.values == e)[0] for e in eps}; b = []
        for _ in range(2000):
            j = np.concatenate([idx[e] for e in rng.choice(eps, len(eps))]); v = auc(y[j], C[f].values[j])
            if np.isfinite(v):
                b.append(v)
        perm = np.array([auc(rng.permutation(y), C[f].values) for _ in range(5000)])
        single[f] = dict(auc=round(a, 3), ci=[round(float(np.percentile(b, 2.5)), 3), round(float(np.percentile(b, 97.5)), 3)],
                         p=round(float((np.abs(perm - 0.5) >= abs(a - 0.5)).mean()), 4),
                         med_fall=round(float(C.loc[y == 0, f].median()), 2), med_aval=round(float(C.loc[y == 1, f].median()), 2))
    res["seismic_single"] = single

    def loo(cols, yy):
        s = np.full(len(yy), np.nan)
        for e in ep.unique():
            m = (ep == e).values
            if len(set(yy[~m])) == 2:
                X = C.loc[~m, cols].values.copy(); Xt = C.loc[m, cols].values.copy()
                for k, c in enumerate(cols):
                    if c in FE[:3]:
                        X[:, k] = np.log10(np.clip(X[:, k], 0.5, None)); Xt[:, k] = np.log10(np.clip(Xt[:, k], 0.5, None))
                s[m] = make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000)).fit(X, yy[~m]).predict_proba(Xt)[:, 1]
        return auc(yy, s)
    res["seismic_loo"] = {}
    for nm, cols in (("timing", FE[:3]), ("all7", FE)):
        a = loo(cols, y); perm = np.array([loo(cols, rng.permutation(y)) for _ in range(300)])
        res["seismic_loo"][nm] = dict(auc=round(a, 3), p=round(float((perm >= a).mean()), 4), null_95=round(float(np.percentile(perm, 95)), 3))
    res["winter_flag_auc"] = round(auc(y, C.winter.values), 3)
    print("seismic", json.dumps(res["seismic_n"]), json.dumps(res["season_table"]), flush=True)
    print("single", json.dumps(single), flush=True); print("loo", json.dumps(res["seismic_loo"]), "winter", res["winter_flag_auc"], flush=True)
    # infrasound
    Fe = pd.read_csv(os.path.join(FS, "events.csv")); Fe = Fe[Fe.kind == "ref"]
    rows = []
    for r in Fe.itertuples():
        v = infra_event(r.id, r.s_t)
        if v:
            v.update(id=r.id, cls=r.cls); rows.append(v)
    I = pd.DataFrame(rows).merge(R[["id", "group", "source", "date", "month", "winter"]], on="id", how="left")
    I["group"] = I.group.fillna(I.cls); I.to_csv(f"{O}/infra_events.csv", index=False)
    grp = lambda d: dict(n=int(len(d)), frac=round(float(d.frac.mean()), 3), frac_opp=round(float(d.frac_opp.mean()), 3), frac_noise=round(float(d.frac_noise.mean()), 3),
                         any=round(float((d.see >= 1).mean()), 3), two=round(float((d.see >= 2).mean()), 3), any_opp=round(float((d.see_opp >= 1).mean()), 3),
                         two_opp=round(float((d.see_opp >= 2).mean()), 3), best_F_med=round(float(d.best_F.median()), 2))
    res["infra_by_group_all_sources"] = {g: grp(d) for g, d in I.groupby("group")}
    Cu = I[I.source.isin(["ESEC", "NPS"]) & I.group.isin(FALL + AVAL)]
    res["infra_esec_nps_events"] = Cu[["id", "group", "source", "date", "n_arr", "see", "see_opp", "see_noise", "frac", "best_s", "best_F", "lag_med", "seen_by"]].round(2).to_dict(orient="records")
    yi = Cu.group.isin(AVAL).astype(int).values
    if len(set(yi)) == 2:
        res["infra_auc_esec_nps"] = {k: round(auc(1 - yi, Cu[k].values), 3) for k in ("frac", "see", "best_s", "best_F")}   # falls higher -> > 0.5
    Fl = I[(I.source == "flow log") & I.group.isin(FALL + AVAL)]
    res["infra_flowlog_events"] = Fl[["id", "group", "date", "n_arr", "see", "see_opp", "frac", "best_s", "seen_by"]].round(2).to_dict(orient="records")
    for k in ("infra_by_group_all_sources", "infra_esec_nps_events", "infra_auc_esec_nps", "infra_flowlog_events"):
        print(k, json.dumps(res.get(k), default=str), flush=True)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print("TEST_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["beam", "test"]); a = ap.parse_args()
    os.makedirs(O, exist_ok=True)
    run_beam() if a.step == "beam" else test()
