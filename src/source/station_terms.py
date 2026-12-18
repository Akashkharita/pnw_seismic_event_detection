"""PhD phase 1b: station terms for the propagation features, from point sources (4 Dec 2026).

propagation_test.py found avalanche durations shrinking (-2.4 s/km) and their 10-18 Hz share growing (+0.9 dB/km)
with distance, on raw counts. Before reading that as source physics, remove what each station adds by itself
(instrument, site, local scattering): measure the same features on near-point sources at the same place and take the
part that belongs to the station.

Point sources: PNSN summit LF earthquakes (located, 2010-2025) and REDPy icequakes (one per family and year, located
by the catalog v3 su within t0 - 30 .. t0 + 120 s, else dropped). They sit where the mass movements start and are short,
so their station-to-station feature differences are path + site + instrument.
  fetch   every station within MULTI_KM (full_network_features fetch machinery) -> full_net/wave_multi/<id>.npz
  feats   propagation_test.station_feats on velocity (path_site.to_velocity, channel-epoch response) for the point
          sources and the clean mass-movement references -> W/station_terms/stations.parquet
  test    per feature: OLS on the point sources, feature ~ event + b*R + station-channel term; terms with >= MIN_N
          events; mass-movement references corrected by the terms; within-event distance slopes (event fixed effects,
          SNR as covariate) raw vs corrected vs the point-source slope b, per group; rock vs avalanche AUC per distance
          bin on the corrected features
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/station_terms.py fetch|feats|test
Out: W/station_terms/{events.csv, stations.parquet, terms.csv, result.json}
"""
import os, sys, json, argparse, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
import propagation_test as PT                                  # noqa: E402
W = P.W; O = os.path.join(W, "station_terms"); WM = os.path.join(W, "full_net", "wave_multi")
FEATS = ["dur_s", "rise_s", "hf_db", "spiky"]
MIN_N, N_ICE, SEED = 8, 160, 0


def point_sources():
    U = pd.read_csv(os.path.join(W, "refs_used.csv")); U = U[U.cls.isin(["icequake", "summit LF"])].copy()
    U["t"] = pd.to_datetime(U.t0, utc=True, format="ISO8601")
    I = U[U.cls == "icequake"].assign(fam=lambda d: d.id.str.extract(r"redpy(\d+)_")[0], yr=lambda d: d.t.dt.year)
    I = I.groupby(["fam", "yr"]).head(1).sample(frac=1, random_state=SEED).head(N_ICE)
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["onset_utc", "lat", "lon", "M"])
    c["t"] = pd.to_datetime(c.onset_utc, utc=True, format="ISO8601"); c = c.dropna(subset=["lat"]).sort_values("t").reset_index(drop=True)
    tt = c.t.values
    keep = []
    for k, r in I.iterrows():
        a, b = np.searchsorted(tt, (r.t - pd.Timedelta(seconds=30)).to_datetime64()), np.searchsorted(tt, (r.t + pd.Timedelta(seconds=120)).to_datetime64())
        if b > a:
            j = a + int(np.argmax(c.M.values[a:b])); I.loc[k, ["lat", "lon"]] = [c.lat[j], c.lon[j]]; keep.append(k)
    E = pd.concat([U[U.cls == "summit LF"], I.loc[keep]])
    return E[["id", "cls", "lat", "lon", "t0"]].assign(kind="point")


def fetch(procs=8):
    import full_network_features as FN
    os.makedirs(O, exist_ok=True)
    E = point_sources(); E.to_csv(os.path.join(O, "events.csv"), index=False)
    print(E.cls.value_counts().to_dict(), flush=True)
    FN.events = lambda: E.assign(t0=pd.to_datetime(E.t0, utc=True, format="ISO8601"), t1=pd.to_datetime(E.t0, utc=True, format="ISO8601"))
    FN.fetch(procs)


def _feats(r):
    warnings.filterwarnings("ignore")
    p = os.path.join(WM, f"{r['id']}.npz")
    if not os.path.exists(p):
        return []
    z = np.load(p, allow_pickle=True); t_start = pd.Timestamp(str(z["start"]))
    off = (pd.Timestamp(r["t0"]) - t_start).total_seconds(); out = []
    for i in range(len(z["data"])):
        x = np.asarray(z["data"][i], np.float64); fs = float(z["fs"][i]); ns, cha = str(z["stations"][i]), str(z["channel"][i])
        if len(x) < (off + 60) * fs or np.allclose(x, 0) or not np.isfinite(x).all():
            continue
        try:
            import scipy.signal as ss
            v = P.to_velocity(ss.detrend(x * ss.windows.tukey(len(x), 0.02)), fs, ns, cha, t_start + pd.Timedelta(off, "s"))
        except Exception:
            v = None
        if v is None:
            continue
        f = PT.station_feats(v, fs, off)
        if f is None:
            continue
        out.append(dict(id=r["id"], kind=r["kind"], group=r["group"], sta=ns, cha=cha, key=f"{ns}.{cha}", fs=fs,
                        d_km=float(PT.km(r["lat"], r["lon"], float(z["lat"][i]), float(z["lon"][i]))), **f))
    return out


def feats():
    E = pd.read_csv(os.path.join(O, "events.csv")).assign(group=lambda d: d.cls)
    R = pd.read_csv(os.path.join(W, "propagation", "events.csv")); R = R[R["loc"] != "volcano"].assign(kind="mm")
    A = pd.concat([E, R[["id", "cls", "lat", "lon", "t0", "kind", "group"]]], ignore_index=True)
    with Pool(16) as p:
        S = pd.DataFrame([x for y in p.map(_feats, A.to_dict("records"), chunksize=2) for x in y])
    S.to_parquet(os.path.join(O, "stations.parquet"), index=False)
    print(S.groupby("kind").id.nunique().to_dict(), len(S), "rows", flush=True)


def test():
    import statsmodels.formula.api as smf
    from sklearn.metrics import roc_auc_score
    S = pd.read_parquet(os.path.join(O, "stations.parquet")); S = S[S.snr_db >= 10]
    Pt, M = S[S.kind == "point"], S[S.kind == "mm"].copy()
    res = dict(n_point=int(Pt.id.nunique()), n_mm=M.groupby("group").id.nunique().to_dict(), feats={})
    terms = []
    for f in FEATS:
        d = Pt.dropna(subset=[f]); n = d.groupby("key").id.nunique(); d = d[d.key.isin(n[n >= MIN_N].index)]
        m = smf.ols(f"{f} ~ C(id) + d_km + C(key, Sum)", d).fit()
        keys = sorted(d.key.unique()); st = {}
        for k in keys[:-1]:
            st[k] = float(m.params.get(f"C(key, Sum)[S.{k}]", 0.0))
        st[keys[-1]] = -sum(st.values())
        terms += [dict(feat=f, key=k, term=v, n=int(n[k])) for k, v in st.items()]
        M[f + "_c"] = M[f] - M.key.map(st)
        r = dict(point_slope_per_km=round(float(m.params["d_km"]), 3), point_slope_p=round(float(m.pvalues["d_km"]), 4),
                 term_sd=round(float(np.std(list(st.values()))), 2), mm_rows_with_term=round(float(M[f + "_c"].notna().mean()), 2), groups={})
        for g, dd in M.groupby("group"):
            row = {}
            for col in (f, f + "_c"):
                q = dd.dropna(subset=[col])
                if q.id.nunique() >= 4 and len(q) >= 20:
                    mm = smf.ols(f"{col} ~ C(id) + d_km + snr_db", q).fit()
                    row["raw" if col == f else "corrected"] = dict(slope=round(float(mm.params["d_km"]), 3), p=round(float(mm.pvalues["d_km"]), 4))
            r["groups"][g] = row
        RA = M[M.group.isin(["rockfall", "snow avalanche"])].dropna(subset=[f + "_c"]).assign(bin=lambda d: pd.cut(d.d_km, PT.BINS))
        r["auc_by_bin"] = {}
        for b, g in RA.groupby("bin"):
            ev = g.groupby(["id", "group"])[f + "_c"].median().reset_index(); y = (ev.group == "snow avalanche").astype(int)
            if y.nunique() == 2 and min(y.sum(), (1 - y).sum()) >= 4:
                u = roc_auc_score(y, ev[f + "_c"]); r["auc_by_bin"][str(b)] = round(float(max(u, 1 - u)), 3)
        res["feats"][f] = r
        print(f, json.dumps(r), flush=True)
    pd.DataFrame(terms).to_csv(os.path.join(O, "terms.csv"), index=False)
    M.to_parquet(os.path.join(O, "mm_corrected.parquet"), index=False)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1)
    print("ST_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["fetch", "feats", "test"]); a = ap.parse_args()
    dict(fetch=fetch, feats=feats, test=test)[a.step]()
