"""Label the tier A+B su sample with the two-axis theory, with probabilities, and check the labels two independent ways (8 Dec 2026).

Rule (C112, C113): rise time separates quakes from mass movements (MM); onset P separates snow avalanches from falls.
  (both logistic fits on the standardised feature, C = 1, balanced classes)
  step 1  p_mm   = logistic(log10 rise_bb_r), refs icequake + summit LF vs rock/ice fall + snow avalanche (all refs with rise)
  step 2  p_aval = logistic(P), P = PhaseNet 'instance' from first arrival to peak (pn_wide), median over stations with
          SNR >= 15 dB; refs falls vs snow avalanches with 3-comp SNR >= 35 dB. Applied only to su with 3-comp SNR >= 35 dB
          (where P was validated) AND, since 8 Dec (C122, C123), only to near-field, larger events: nearest 3-comp station
          <= D_MAX km and size >= SIZE_MIN (size = median over stations of log10(peak 2-8 Hz velocity [m/s] x distance [km]),
          size_test.one; the fall/avalanche P contrast is absent below the median avalanche size and at 10-30 km).
          Outside these gates the type of a mass movement is left unknown (P_gate says which gate failed).
  probabilities  p_quake = 1 - p_mm; p_fall = p_mm (1 - p_aval); p_avalanche = p_mm p_aval  (balanced classes = equal priors)
  uncertainty    500 bootstrap refits of both steps on resampled references: 5th / 95th percentile of each probability
  label          the class with probability >= 0.7, else 'uncertain' (for MM with unknown type: 'mass movement (type ?)'
                 when p_mm >= 0.7)
Checks
  shape    1-s 2-20 Hz vertical envelope at the nearest station (SNR >= 15 dB) from first arrival - 5 s to + 115 s, log10,
           peak-normalised; correlation with every reference (3-comp SNR >= 25 dB) -> 5-nearest-reference class vote.
           Agreement with the rule label (confident labels only): confusion, Cohen kappa, and kappa under 200 shuffles of
           the reference classes (null).
  location well-located su (loc_ok, spread < 1.5 km) vs reference locations: distance to the nearest reference of each
           class; share of su whose nearest-reference class equals their label, vs 1000 label shuffles (dominated by the
           many quake references); class-balanced: su labelled c vs other su, distance to the nearest class-c reference
           (one-sided Mann-Whitney); elevation and
           distance from summit per label vs the same for the references.
  ~/miniconda3/envs/surface/bin/python src/source/theory_label.py envelopes|size|label|check
Out: W/audit/theory_labels/{envelopes.npz, labels.parquet, label.json, check.json}
"""
import os, sys, json, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
import pn_wide, pn3c
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/theory_labels"; I3 = pn3c.I3; PRE = pn3c.PRE
REF = {"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche"}
SU_ST = os.environ.get("SU_ST", f"{W}/audit/su_all/pn_wide_stations.parquet"); SNR_P = 35.0; THR = 0.7; NB = 500
SIZE_MIN, D_MAX = -5.21, 5.0                                   # P-axis gates (C123 median avalanche size; C121/C122 near field)


def _env1(eid):
    """Nearest station with SNR >= 15 dB: log10 1-s envelope (2-20 Hz, Z), first arrival - 5 ... + 115 s, at 1 Hz."""
    from scipy.signal import butter, sosfiltfilt, hilbert
    p = f"{I3}/{eid}.npz"
    if not os.path.exists(p):
        return eid, None, np.nan
    sites = np.load(p, allow_pickle=True)["sites"][0]
    for sta in sorted(sites, key=lambda k: sites[k]["d_km"]):
        s = sites[sta]; z = s["data"][0].astype(float); fs = s["fs"]; tm = pn_wide._times(z, fs)
        if tm is None:
            continue
        y = sosfiltfilt(butter(4, [2.0, min(20.0, 0.45 * fs)], btype="band", fs=fs, output="sos"), z - z.mean())
        n = int(fs); e = np.convolve(np.abs(hilbert(y)), np.ones(n) / n, "same"); t = np.arange(len(e)) / fs - PRE
        g = np.interp(tm[0] + np.arange(-5, 115), t, e, right=np.nan)
        return eid, np.log10(g / np.nanmax(g) + 1e-4), float(s["d_km"])
    return eid, None, np.nan


def envelopes():
    os.makedirs(O, exist_ok=True)
    R = pd.read_csv(f"{W}/env_store/events.csv"); R = R[R.group.isin(REF)]
    ids = list(R.id) + open(f"{W}/audit/su_all/ids.txt").read().split()
    with Pool(16) as p:
        out = p.map(_env1, ids, chunksize=16)
    ok = [(i, v, d) for i, v, d in out if v is not None]
    np.savez_compressed(f"{O}/envelopes.npz", ids=np.array([o[0] for o in ok]), env=np.stack([o[1] for o in ok]).astype(np.float32),
                        d_km=np.array([o[2] for o in ok])); print(len(ok), "envelopes ENV_DONE", flush=True)


def size():
    """Size (reduced amplitude) and nearest 3-comp station distance for every su with pn_wide stations (SU_ST)."""
    import size_test as ST
    st = pd.read_parquet(SU_ST); st = st[st.snr_db >= 15]
    todo = [(i, {r.sta: (r.t_first, r.t_peak) for r in d.itertuples()}) for i, d in st.groupby("id")]
    with Pool(16) as p:
        A = pd.DataFrame([x for y in p.imap(ST.one, todo, chunksize=32) for x in y])
    A["red"] = np.log10(A.A * A.d_km)
    S = A.groupby("id").agg(size=("red", "median"), d_near=("d_km", "min")).reset_index()
    S.to_parquet(f"{O}/size.parquet", index=False); print(len(S), "events SIZE_DONE", flush=True)


def _refs():
    from four_class import MAP  # noqa: F401  (same class map as earlier steps)
    R = pd.read_parquet(f"{W}/physics_lab/events.parquet", columns=["id", "group", "rise_bb_r"]); R = R[R.group.isin(REF)].dropna().copy()
    R["c"] = R.group.map(REF)
    V = pd.read_csv(f"{W}/audit/su3d/pn_wide_events.csv")[["id", "p_wide", "snr_old"]]
    return R.merge(V, on="id", how="left")


def _fit(x, y):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, class_weight="balanced")).fit(x.reshape(-1, 1), y)


def _p50(m):
    """Feature value where the fitted probability is 0.5."""
    sc, lg = m[0], m[-1]; return float(sc.mean_[0] - lg.intercept_[0] / lg.coef_[0][0] * sc.scale_[0])


def label():
    R = _refs(); lr = np.log10(R.rise_bb_r.clip(lower=0.5)).values; ymm = (R.c != "quake").astype(int).values
    F = R[R.c.isin(["fall", "avalanche"]) & (R.snr_old >= SNR_P)].dropna(subset=["p_wide"]); ya = (F.c == "avalanche").astype(int).values
    S = pd.read_parquet(f"{W}/physics_catalog/events.parquet", columns=["id", "rise_bb_r", "M", "snr_db", "month", "year", "fire", "sens"]).rename(columns={"snr_db": "snr_cat"})
    st = pd.read_parquet(SU_ST); st = st[st.snr_db >= 15]
    P = st.groupby("id").agg(P=("p_wide", "median"), snr3c=("snr_db", "median"), n_sta_p=("p_wide", "size")).reset_index()
    S = S.merge(P, on="id", how="left").merge(pd.read_parquet(f"{O}/size.parquet"), on="id", how="left")
    xs = np.log10(S.rise_bb_r.clip(lower=0.5)).values
    S["P_gate"] = np.select([S.P.isna(), S.snr3c < SNR_P, ~(S.d_near <= D_MAX), ~(S["size"] >= SIZE_MIN)],
                            ["no P", "SNR < 35", f"far (> {D_MAX:g} km)", "small"], "ok")
    okP = (S.P_gate == "ok").values
    m1 = _fit(lr, ymm); m2 = _fit(F.p_wide.values, ya)
    S["p_mm"] = m1.predict_proba(xs.reshape(-1, 1))[:, 1]; S["p_aval_mm"] = np.where(okP, m2.predict_proba(S.P.fillna(0).values.reshape(-1, 1))[:, 1], np.nan)
    rng = np.random.default_rng(0); B1, B2 = [], []
    for _ in range(NB):
        i = rng.integers(0, len(lr), len(lr)); j = rng.integers(0, len(ya), len(ya))
        if len(set(ymm[i])) < 2 or len(set(ya[j])) < 2:
            continue
        B1.append(_fit(lr[i], ymm[i]).predict_proba(xs.reshape(-1, 1))[:, 1])
        B2.append(_fit(F.p_wide.values[j], ya[j]).predict_proba(S.P.fillna(0).values.reshape(-1, 1))[:, 1])
    B1, B2 = np.array(B1), np.array(B2)
    pq, pf, pa = 1 - B1, B1 * (1 - B2), B1 * B2
    S["p_quake"] = 1 - S.p_mm; S["p_fall"] = S.p_mm * (1 - S.p_aval_mm); S["p_avalanche"] = S.p_mm * S.p_aval_mm
    for nm, b in (("p_quake", pq), ("p_mm", B1), ("p_fall", pf), ("p_avalanche", pa)):
        S[nm + "_lo"] = np.percentile(b, 5, axis=0); S[nm + "_hi"] = np.percentile(b, 95, axis=0)
    for nm in ("p_fall", "p_avalanche"):
        S.loc[~okP, [nm, nm + "_lo", nm + "_hi"]] = np.nan
    S["label"] = np.select([S.p_quake >= THR, S.p_fall >= THR, S.p_avalanche >= THR, S.p_mm >= THR],
                           ["quake-like", "fall-like", "avalanche-like", np.where(okP, "mass movement (mixed)", "mass movement (type ?)")], "uncertain")
    S["P_ok"] = okP; S.to_parquet(f"{O}/labels.parquet", index=False)
    res = dict(n=int(len(S)), n_with_P=int(S.P.notna().sum()), n_P_ok=int(okP.sum()), P_gate=S.P_gate.value_counts().to_dict(),
               gates=dict(snr=SNR_P, size_min=SIZE_MIN, d_max_km=D_MAX), labels=S.label.value_counts().to_dict(),
               labels_P_ok=S[okP].label.value_counts().to_dict(),
               step1=dict(coef_std=round(float(m1[-1].coef_[0][0]), 3), rise_s_at_p05=round(10 ** _p50(m1), 2), n=[int((ymm == 0).sum()), int(ymm.sum())]),
               step2=dict(coef_std=round(float(m2[-1].coef_[0][0]), 3), P_at_p05=round(_p50(m2), 3), n=[int((ya == 0).sum()), int(ya.sum())]),
               p_avalanche_given_mm_range=[round(float(np.nanmin(S.p_aval_mm)), 3), round(float(np.nanmax(S.p_aval_mm)), 3)],
               median_interval_width=dict(p_mm=round(float((S.p_mm_hi - S.p_mm_lo).median()), 3), p_avalanche=round(float((S.p_avalanche_hi - S.p_avalanche_lo).median()), 3)),
               winter_share=S.assign(w=S.month.isin([11, 12, 1, 2, 3, 4])).groupby("label").w.mean().round(3).to_dict(),
               heard_share=S[S.sens >= 0.5].groupby("label").fire.agg(["mean", "size"]).round(3).to_dict(orient="index"))
    json.dump(res, open(f"{O}/label.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


def check():
    from sklearn.metrics import cohen_kappa_score
    Z = np.load(f"{O}/envelopes.npz", allow_pickle=True); ids = Z["ids"]; E = np.nan_to_num(Z["env"], nan=-4.0)
    E = (E - E.mean(1, keepdims=True)) / (E.std(1, keepdims=True) + 1e-9); pos = {k: i for i, k in enumerate(ids)}
    R = _refs(); R = R[(R.snr_old >= 25) & R.id.isin(pos)]
    L = pd.read_parquet(f"{O}/labels.parquet"); L = L[L.id.isin(pos)]
    Er = E[[pos[i] for i in R.id]]; Es = E[[pos[i] for i in L.id]]; C = Es @ Er.T / E.shape[1]
    rc = R.c.values; cls = np.array(["quake", "fall", "avalanche"])

    def vote(rcl, k=5):
        nn = np.argsort(-C, 1)[:, :k]; v = np.stack([(rcl[nn] == c).sum(1) for c in cls], 1); return cls[np.argmax(v, 1)]
    L["shape_class"] = vote(rc); L["shape_cc_best"] = C.max(1)
    conf = L[L.label.isin(["quake-like", "fall-like", "avalanche-like"])].copy(); conf["lab"] = conf.label.str.replace("-like", "")
    k = cohen_kappa_score(conf.lab, conf.shape_class); rng = np.random.default_rng(0); null = []
    for _ in range(200):
        sv = vote(rng.permutation(rc)); null.append(cohen_kappa_score(conf.lab, pd.Series(sv, index=L.index).loc[conf.index]))
    mm = L[L.label.str.startswith(("fall", "avalanche", "mass"))]
    res = dict(n_refs=R.c.value_counts().to_dict(), n_su=int(len(L)), shape=dict(confusion=pd.crosstab(conf.lab, conf.shape_class).to_dict(orient="index"),
               kappa=round(float(k), 3), kappa_null_95=round(float(np.percentile(null, 95)), 3), p=round(float((np.array(null) >= k).mean()), 4),
               agree_quake_vs_mm=round(float(((conf.lab == "quake") == (conf.shape_class == "quake")).mean()), 3),
               shape_class_of_mm_type_unknown=mm[mm.label.str.contains("type")].shape_class.value_counts().to_dict()))
    # location
    Rall = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "group", "lat", "lon", "elev"]); Rall = Rall[Rall.group.isin(REF)].dropna(subset=["lat"]); Rall["c"] = Rall.group.map(REF)
    Cc = pd.read_parquet(f"{W}/catalog_columns.parquet", columns=["id", "lat", "lon", "loc_ok", "loc_spread_km", "surf_elev_km", "d_summit_km"])
    G = conf.merge(Cc, on="id"); G = G[G.loc_ok.fillna(False).astype(bool) & (G.loc_spread_km < 1.5)]
    km = lambda a, b, c, d: 111.2 * np.hypot(a - c, (b - d) * np.cos(np.radians(46.85)))
    D = np.stack([km(G.lat.values[:, None], G.lon.values[:, None], Rall[Rall.c == c].lat.values[None, :], Rall[Rall.c == c].lon.values[None, :]).min(1) for c in cls], 1)
    near = cls[np.argmin(D, 1)]; obs = float((near == G.lab.values).mean())
    null = [float((near == rng.permutation(G.lab.values)).mean()) for _ in range(1000)]
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "trends")); from sectors import sector
    _, rr = sector(Rall.lat.to_numpy(float), Rall.lon.to_numpy(float)); Rall["d_summit_km"] = rr
    res["location"] = dict(n=G.lab.value_counts().to_dict(), n_refs=Rall.c.value_counts().to_dict(), nearest_ref_class_matches=round(obs, 3),
                           null_mean=round(float(np.mean(null)), 3), null_95=round(float(np.percentile(null, 95)), 3), p=round(float((np.array(null) >= obs).mean()), 4),
                           confusion=pd.crosstab(G.lab, near).to_dict(orient="index"),
                           median_km_to_nearest_ref={c: G.assign(d=D[:, k]).groupby("lab").d.median().round(2).to_dict() for k, c in enumerate(cls)},
                           d_summit_su=G.groupby("lab").d_summit_km.median().round(2).to_dict(), d_summit_refs=Rall.groupby("c").d_summit_km.median().round(2).to_dict(),
                           elev_su_km=G.groupby("lab").surf_elev_km.median().round(2).to_dict(), elev_refs_km=(Rall.groupby("c").elev.median() / 1000).round(2).to_dict())
    # class-balanced location test: are su labelled c closer to class-c references than su with other labels are?
    from scipy.stats import mannwhitneyu
    res["location"]["closer_to_own_class_refs"] = {}
    for k, c in enumerate(cls):
        a, o = D[G.lab.values == c, k], D[G.lab.values != c, k]
        if len(a) >= 3 and len(o) >= 3:
            res["location"]["closer_to_own_class_refs"][c] = dict(median_km_own=round(float(np.median(a)), 2), median_km_others=round(float(np.median(o)), 2),
                                                                  n=[int(len(a)), int(len(o))], p_one_sided=float("%.3g" % mannwhitneyu(a, o, alternative="less").pvalue))
    L[["id", "shape_class", "shape_cc_best"]].to_parquet(f"{O}/shape.parquet", index=False)
    json.dump(res, open(f"{O}/check.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["envelopes", "size", "label", "check"])
    {"envelopes": envelopes, "size": size, "label": label, "check": check}[ap.parse_args().step]()
