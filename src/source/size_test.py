"""Does onset P depend on event size? (8 Dec 2026)

Motivation: the low-P avalanche signature holds for Rainier references and large documented ESEC Cascade avalanches (C112,
C121) but not for Wes's small autumn Rainier avalanches (C119) or the NWAC D3 of 2 Dec 2026 (C120). If P rises as
avalanches get smaller, the rule only works above some size.
Events whose class does not come from P: Rainier references (env_store: fall / avalanche / quake), ESEC Cascades (esecw*),
ESEC Alps (esecA*), Wes's labels (wes*: av = avalanche, eq/lf/iq/lp = quake; su, rs kept as their own groups), and the
NWAC-matched avalanche (wes2541, class avalanche, source NWAC).
Per station (all stations kept by fetch3c / esec_alps, SNR >= 15 dB from pn_wide): Z counts -> m/s with the channel's
sensitivity (PNW: feasibility.stations scale; EIDA: RoutingClient response, cached), 2-8 Hz, 1-s envelope; A = its peak
within first arrival - 3 ... peak + 60 s; reduced amplitude log10(A * d_km) (1/r spreading; not a magnitude, a size proxy
comparable across networks); event size = median over stations. Duration = nearest station, first arrival to the last
second above 3 x noise within 240 s.
Tests: P vs size (Spearman) within avalanches and within falls, per source and pooled; the same with log10 nearest distance
as a covariate (OLS); size by source (are Wes's avalanches smaller?); fall vs avalanche P AUC within size halves.
  ~/miniconda3/envs/surface/bin/python src/source/size_test.py
Out: W/audit/size_test/{events.csv, result.json}
"""
import os, sys, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
warnings.filterwarnings("ignore")
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/size_test"; I3 = f"{W}/full_net/wave3c"; PRE = 60.0
REF = {"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche"}
WES = {"av": "avalanche", "eq": "quake", "lf": "quake", "iq": "quake", "lp": "quake", "su": "su", "rs": "rs"}
_S = None


def _scale_pnw(ns, cha, t):
    global _S
    if _S is None:
        import feasibility as FZ
        _S = FZ.stations()
    s = _S[(_S.ns == ns) & (_S.cha == cha) & (_S.start <= t) & (_S.end > t)]
    return float(s.scale.iloc[0]) if len(s) and np.isfinite(s.scale.iloc[0]) else np.nan


def _scale_eida(ns, cha, t):
    p = f"{O}/eida_scale.json"; C = json.load(open(p)) if os.path.exists(p) else {}
    k = f"{ns}.{cha}.{t.year}-{t.month:02d}-{t.day:02d}"
    if k not in C:
        from obspy import UTCDateTime
        from obspy.clients.fdsn import RoutingClient
        n, s = ns.split(".")
        try:
            inv = RoutingClient("eida-routing").get_stations(network=n, station=s, channel=cha, starttime=UTCDateTime(t.to_pydatetime()),
                                                             endtime=UTCDateTime(t.to_pydatetime()) + 60, level="response")
            sens = inv[0][0][0].response.instrument_sensitivity
            C[k] = float(sens.value) if str(sens.input_units).upper() in ("M/S", "M/SEC") else None
        except Exception:
            C[k] = None
        json.dump(C, open(p, "w"))
    return C[k] if C[k] else np.nan


def one(args):
    eid, st = args
    from scipy.signal import butter, sosfiltfilt, hilbert
    p = f"{I3}/{eid}.npz"
    if not os.path.exists(p):
        return []
    z = np.load(p, allow_pickle=True); sites = z["sites"][0]; out = []
    for sta, s in sites.items():
        r = st.get(sta)
        if r is None:
            continue
        t = pd.Timestamp(s["start"]).tz_convert("UTC") if pd.Timestamp(s["start"]).tzinfo else pd.Timestamp(s["start"], tz="UTC")
        sc = _scale_eida(sta, s["cha"][0], t) if eid.startswith("esecA") else _scale_pnw(sta, s["cha"][0], t)
        fs = s["fs"]; x = s["data"][0].astype(float); x -= x.mean()
        y = sosfiltfilt(butter(4, [2.0, min(8.0, 0.45 * fs)], btype="band", fs=fs, output="sos"), x)
        n = max(1, int(fs)); e = np.convolve(np.abs(hilbert(y)), np.ones(n) / n, "same"); tt = np.arange(len(e)) / fs - PRE
        w = (tt >= r[0] - 3) & (tt <= r[1] + 60); noise = np.median(e[(tt >= -55) & (tt < -10)]) + 1e-20
        above = np.where((e > 3 * noise) & (tt >= r[0]) & (tt <= r[0] + 240))[0]
        out.append(dict(id=eid, sta=sta, d_km=float(s["d_km"]), A=float(e[w].max() / sc) if w.any() and np.isfinite(sc) else np.nan,
                        dur=float(tt[above[-1]] - r[0]) if len(above) else np.nan))
    return out


def main():
    import wes_blind as WB
    os.makedirs(O, exist_ok=True)
    ST = pd.concat([pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet"), pd.read_parquet(f"{W}/audit/wes_blind/pn_wide_stations.parquet"),
                    pd.read_parquet(f"{W}/audit/esec_world/pn_wide_stations.parquet"), pd.read_parquet(f"{W}/audit/esec_alps/pn_wide_stations.parquet")])
    ST = ST.drop_duplicates(["id", "sta"]).reset_index(drop=True)          # unique index: wes_blind._ev uses .loc on idxmax
    Rr = pd.read_csv(f"{W}/env_store/events.csv"); Rr = Rr[Rr.group.isin(REF)]
    G = [pd.DataFrame(dict(id=Rr.id, c=Rr.group.map(REF), src="Rainier refs"))]
    for f, src in ((f"{W}/audit/esec_world/events.csv", "ESEC Cascades"), (f"{W}/audit/esec_alps/events.csv", "ESEC Alps")):
        e = pd.read_csv(f); G.append(pd.DataFrame(dict(id=e.id, c=e.cls, src=src)))
    w = pd.read_csv(f"{W}/audit/wes_blind/events.csv"); w = w[w.label.isin(WES)]
    G.append(pd.DataFrame(dict(id=w.id, c=w.label.map(WES), src="Wes Oct-Nov 2026")))
    G = pd.concat(G); G.loc[G.id == "wes2541", ["c", "src"]] = ["avalanche", "NWAC 2 Dec 2026"]
    G = G[G.id.isin(set(ST.id))]
    S15 = ST[ST.snr_db >= 15]; stmap = {i: {r.sta: (r.t_first, r.t_peak) for r in d.itertuples()} for i, d in S15.groupby("id")}
    todo = [(i, stmap[i]) for i in G.id if i in stmap]
    # EIDA scales first, serially (one cache file), then everything in parallel
    for a in [t for t in todo if t[0].startswith("esecA")]:
        one(a)
    with Pool(16) as p:
        A = pd.DataFrame([x for y in p.map(one, todo, chunksize=8) for x in y])
    A["red"] = np.log10(A.A * A.d_km)
    sz = A.groupby("id").agg(size=("red", "median"), n_amp=("red", lambda v: int(np.isfinite(v).sum())), d_near=("d_km", "min"))
    dur = A.loc[A.groupby("id").d_km.idxmin()].set_index("id").dur.rename("dur_near")
    X = WB._ev(ST).merge(G, on="id").merge(sz.reset_index(), on="id", how="left").merge(dur.reset_index(), on="id", how="left")
    X.to_csv(f"{O}/events.csv", index=False)
    from scipy.stats import spearmanr
    import statsmodels.api as sm
    res = dict(n=X.groupby(["src", "c"]).size().unstack(fill_value=0).to_dict(orient="index"),
               size_by_src_class={f"{s}|{c}": dict(n=int(len(d)), size_med=round(float(d["size"].median()), 2), size_iqr=[round(float(d["size"].quantile(q)), 2) for q in (.25, .75)],
                                                   P_med=round(float(d.P.median()), 3), dur_med=round(float(d.dur_near.median()), 1), d_near_med=round(float(d.d_near.median()), 1))
                                  for (s, c), d in X.groupby(["src", "c"])})

    def corr(d, nm):
        d = d.dropna(subset=["size", "P"])
        if len(d) < 6:
            return dict(n=int(len(d)))
        r = spearmanr(d["size"], d.P); r2 = spearmanr(d.dur_near, d.P, nan_policy="omit")
        m = sm.OLS(d.P.values, sm.add_constant(np.c_[d["size"], np.log10(d.d_near.clip(lower=0.2))])).fit(); ci = np.asarray(m.conf_int())
        return dict(n=int(len(d)), rho_size=round(float(r[0]), 3), p_size=float("%.3g" % r[1]), rho_dur=round(float(r2[0]), 3), p_dur=float("%.3g" % r2[1]),
                    ols_size_coef=round(float(m.params[1]), 3), ols_size_ci=[round(float(x), 3) for x in ci[1]],
                    ols_logd_coef=round(float(m.params[2]), 3), ols_logd_ci=[round(float(x), 3) for x in ci[2]])
    for c in ("avalanche", "fall", "quake"):
        d = X[X.c == c]; res[f"P_vs_size_{c}_pooled"] = corr(d, c)
        for s, dd in d.groupby("src"):
            res[f"P_vs_size_{c}_{s}"] = corr(dd, c)
    av = X[X.c == "avalanche"].dropna(subset=["size"]); med = float(av["size"].median()); res["aval_size_median"] = round(med, 2)
    for nm, q in (("small", av["size"] < med), ("large", av["size"] >= med)):
        res[f"aval_{nm}"] = dict(n=int(q.sum()), P_med=round(float(av[q].P.median()), 3), share_P_lt_054=round(float((av[q].P < 0.54).mean()), 3),
                                 src=av[q].src.value_counts().to_dict())
    fa = X[X.c.isin(["fall", "avalanche"])].dropna(subset=["size"]); m2 = float(fa["size"].median())
    for nm, q in (("small", fa["size"] < m2), ("large", fa["size"] >= m2)):
        d = fa[q]; res[f"AUC_fall_vs_aval_{nm}_half"] = WB._auc(d[d.c == "fall"].P, d[d.c == "avalanche"].P)
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
