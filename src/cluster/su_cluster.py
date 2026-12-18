"""What are the surface events? Step 1: physical features for a large, honest sample of catalog su (plus eq and noise
anchors), on the same 12-minute, multi-station windows as the known-type reference events in src/subtype, so the
references can later be placed in the same feature space and used to name the clusters.

Sample (from the final catalog, /data/wsd01/ak287/final/catalog.parquet):
  su      N_PER_YEAR per year 2010-2025 (per-year stratified: recent years are denser), random within the year
  eq      N_ANCHOR local earthquakes (label eq), same filters: where real earthquakes land in the su feature space
  noise   N_ANCHOR catalog noise, same filters: where noise lands (a noise / glitch cluster is a candidate su type)
  filters size: median of the 3 best station SNRs (trends/amps.parquet) >= MIN_SNR3 (below ~18 dB the typing tests in
            src/subtype fail, memory su-subtype-feasibility)
          isolated: no other catalog event within the window (LONG_PRE before to LONG_POST after t_onset) with an SNR
            above (own SNR - ISO_DB), so the window peak is this event. Keeps 33% of su >= 18 dB; month shares move
            <= 1.5 points (checked 21 Nov 2026).
Waveforms: vertical, the MULTI_STA nearest stations within MULTI_KM of the event location (summit when unlocated),
  LONG_PRE before to LONG_POST after t_onset (feasibility.fetch_one, the reference events' 'wave_multi' window).
Features per event:
  long-event features (feasibility.long_features) and envelope/spectral features (su_features.extract_features),
  each the median over the 3 stations with the highest event SNR; multi-station features (feasibility.multi_features)
  from all stations; context (month, local hour, location, M) kept apart, not for clustering.

  ~/miniconda3/envs/surface/bin/python src/cluster/su_cluster.py sample|fetch|features

Catalog v3 (--v3, work dir W_V3): the pool is tier A+B of catalog_v3.csv (snr3 from catalog_v3/amps_v3.parquet, the v13
amplitudes of relabel_v3), isolation against every v3 event; su up to N_PER_YEAR_V3 per year, eq and px anchors from
A+B, noise anchors = the v2 sample's noise events (v3 has no noise label); waveforms only from the 16 v3 stations.
v3 events are not located yet (lat/lon empty): windows and station choice centre on the summit.
  ~/miniconda3/envs/surface/bin/python src/cluster/su_cluster.py sample|fetch|features --v3
"""
import os, sys, argparse
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..")); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
sys.path.insert(0, os.path.join(HERE, "..", "retrain")); sys.path.insert(0, os.path.join(HERE, "..", "helens"))
import feasibility as F

W = "/data/wsd01/ak287/cluster"
CATALOG = "/data/wsd01/ak287/final/catalog.parquet"
AMPS = "/data/wsd01/ak287/trends/amps.parquet"
SUMMIT = F.VOLC["Rainier"]
N_PER_YEAR, N_ANCHOR = 1250, 1000
W_V3, N_PER_YEAR_V3 = "/data/wsd01/ak287/cluster_v3", 2500
V3_STATIONS = ["UW.STAR", "UW.RCM", "UW.RCS", "CC.OBSR", "UW.RER", "CC.PANH", "UW.LON", "UW.FMW", "CC.MILD", "CC.PARA",
               "CC.COPP", "CC.PR05", "CC.RUSH", "CC.PR04", "CC.OPCH", "CC.LONR"]
V3 = False
MIN_SNR3, ISO_DB = 18.0, 6.0
SEED = 42
F.W = W                                            # fetch_one writes to W/<sub>/<id>.npz


def sample():
    os.makedirs(W, exist_ok=True)
    c = pd.read_parquet(CATALOG, columns=["id", "t_onset", "label", "lat", "lon", "M", "n_sta", "d_summit_km", "sector"])
    a = pd.read_parquet(AMPS, columns=["id", "snr_db"])
    c["snr3"] = c.id.map(a.groupby("id").snr_db.apply(lambda v: np.median(np.sort(v.values)[-3:])))
    c = c.sort_values("t_onset").reset_index(drop=True)
    t = c.t_onset.values.astype("datetime64[s]").astype(np.int64); snr = c.snr3.fillna(0).values
    lo = np.searchsorted(t, t - F.LONG_PRE); hi = np.searchsorted(t, t + F.LONG_POST, side="right")
    cand = np.where(c.label.isin(["su", "eq", "noise"]).values & (snr >= MIN_SNR3))[0]
    iso = np.zeros(len(c), bool)
    for i in cand:
        j = np.r_[lo[i]:i, i + 1:hi[i]]
        iso[i] = not (len(j) and (snr[j] >= snr[i] - ISO_DB).any())
    P = c[iso].copy()
    P["year"] = P.t_onset.dt.year
    rng = np.random.default_rng(SEED)
    pick = lambda d, n: d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)]
    su = pd.concat([pick(g, N_PER_YEAR) for _, g in P[P.label == "su"].groupby("year")])
    S = pd.concat([su, pick(P[P.label == "eq"], N_ANCHOR), pick(P[P.label == "noise"], N_ANCHOR)])
    S["t0"] = S.t_onset; S["t1"] = S.t_onset
    loc = S.lat.notna()
    S["lat_win"] = np.where(loc, S.lat, SUMMIT[0]); S["lon_win"] = np.where(loc, S.lon, SUMMIT[1])
    S = S.sort_values("t0").reset_index(drop=True)
    S.to_csv(os.path.join(W, "sample.csv"), index=False)
    print("pool (isolated, snr3 >=", MIN_SNR3, "):", P.label.value_counts().to_dict())
    print("sample:", S.label.value_counts().to_dict(), "located:", int(loc.sum()))
    print(S[S.label == "su"].year.value_counts().sort_index().to_dict())


def sample_v3():
    os.makedirs(W, exist_ok=True)
    c = pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "onset_utc", "tier", "label", "n_sta", "lat", "lon", "M"])
    c["id"] = "v2_" + c.event_id.astype(str)                 # relabel_v3 ids (v2_<v3 event_id>), not v2 catalog ids
    c["t_onset"] = pd.to_datetime(c.onset_utc, utc=True)           # tz-aware, as the station epochs in fetch_one
    a = pd.read_parquet("/data/wsd01/ak287/catalog_v3/amps_v3.parquet", columns=["id", "snr_db"])
    c["snr3"] = c.id.map(a.groupby("id").snr_db.apply(lambda v: np.median(np.sort(v.values)[-3:])))
    c = c.sort_values("t_onset").reset_index(drop=True)
    t = c.t_onset.values.astype("datetime64[s]").astype(np.int64); snr = c.snr3.fillna(0).values
    lo = np.searchsorted(t, t - F.LONG_PRE); hi = np.searchsorted(t, t + F.LONG_POST, side="right")
    cand = np.where(c.tier.isin(["A", "B"]).values & (snr >= MIN_SNR3))[0]
    iso = np.zeros(len(c), bool)
    for i in cand:
        j = np.r_[lo[i]:i, i + 1:hi[i]]
        iso[i] = not (len(j) and (snr[j] >= snr[i] - ISO_DB).any())
    P = c[iso].copy()
    P["year"] = P.t_onset.dt.year
    rng = np.random.default_rng(SEED)
    pick = lambda d, n: d.iloc[rng.choice(len(d), min(n, len(d)), replace=False)]
    su = pd.concat([pick(g, N_PER_YEAR_V3) for _, g in P[P.label == "su"].groupby("year")])
    nz = pd.read_csv(os.path.join("/data/wsd01/ak287/cluster", "sample.csv"))
    nz["t_onset"] = pd.to_datetime(nz.t_onset, utc=True, format="ISO8601")
    nz = nz[nz.label == "noise"].assign(id=lambda d: "noise_" + d.id.astype(str), tier="v2", lat=np.nan, lon=np.nan)
    S = pd.concat([su, pick(P[P.label == "eq"], N_ANCHOR), pick(P[P.label == "px"], N_ANCHOR), nz[["id", "t_onset", "label", "snr3", "tier", "year"]]])
    S["t0"] = S.t_onset; S["t1"] = S.t_onset
    loc = S.lat.notna()
    S["lat_win"] = np.where(loc, S.lat, SUMMIT[0]); S["lon_win"] = np.where(loc, S.lon, SUMMIT[1])
    S = S.sort_values("t0").reset_index(drop=True)
    S.to_csv(os.path.join(W, "sample.csv"), index=False)
    print("pool (A+B, isolated, snr3 >=", MIN_SNR3, "):", P.label.value_counts().to_dict())
    print("sample:", S.label.value_counts().to_dict(), "by tier:", S.tier.value_counts().to_dict())
    print(S[S.label == "su"].year.value_counts().sort_index().to_dict())


def _fetch(args):
    r, S = args
    try:
        return F.fetch_one(dict(r, lat=r["lat_win"], lon=r["lon_win"]), S, sub="wave_multi")
    except Exception as ex:
        return "error " + repr(ex)[:120]


def fetch(procs=8):
    os.makedirs(os.path.join(W, "wave_multi"), exist_ok=True)
    R = pd.read_csv(os.path.join(W, "sample.csv"), parse_dates=["t0", "t1"])
    S = F.stations()
    if V3:
        S = S[S.ns.isin(V3_STATIONS)]
    todo = [r for r in R.to_dict("records") if not os.path.exists(os.path.join(W, "wave_multi", f"{r['id']}.npz"))]
    print(len(R), "events,", len(todo), "to fetch", flush=True)
    err = 0
    with Pool(procs, F.init_worker, (Semaphore(4),)) as pool:
        for i, s in enumerate(pool.imap_unordered(_fetch, [(r, S) for r in todo], chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 200 == 0:
                print(f"fetched {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("FETCH_DONE", err, "errors", flush=True)


def _features(r):
    import obspy
    from su_features import extract_features, FEATURE_NAMES
    p = os.path.join(W, "wave_multi", f"{r['id']}.npz")
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    if not len(z["stations"]):
        return dict(id=r["id"], n_sta_rec=0)
    L = [(F.long_features(x, fs), x, fs, ns) for x, fs, ns in zip(z["data"], z["fs"], z["stations"])]
    L = [l for l in L if np.isfinite(l[0]["L_dur_noise_s"])]
    out = dict(id=r["id"], n_sta_rec=len(z["stations"]))
    if L:
        L = sorted(L, key=lambda l: -l[0]["L_snr_db"])[:3]
        out.update(pd.DataFrame([l[0] for l in L]).median().to_dict())
        out["best_stations"] = " ".join(l[3] for l in L)
        E = []
        for _, x, fs, _ in L:
            tr = obspy.Trace(np.asarray(x, np.float64), header=dict(sampling_rate=float(fs)))
            f = extract_features(tr, pre_seconds=F.LONG_PRE)
            if np.isfinite(f.get("duration_s", np.nan)):
                E.append(f)
        if E:
            out.update({k: v for k, v in pd.DataFrame(E).median().items() if k in FEATURE_NAMES})
    out.update(F.multi_features(z, SUMMIT))
    return out


def features(procs=16):
    import warnings
    warnings.filterwarnings("ignore")
    R = pd.read_csv(os.path.join(W, "sample.csv"))
    with Pool(procs) as pool:
        rows = [x for x in pool.imap_unordered(_features, R.to_dict("records"), chunksize=20) if x is not None]
    X = pd.DataFrame(rows)
    X.to_csv(os.path.join(W, "features.csv"), index=False)
    ok = X.L_dur_noise_s.notna() if "L_dur_noise_s" in X else pd.Series(False, index=X.index)
    print(f"features for {len(X)} of {len(R)} events; long features {ok.sum()}; "
          f"multi-station {X.M_env_similarity.notna().sum()}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["sample", "fetch", "features"])
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--v3", action="store_true", help="catalog v3 sample, work dir W_V3")
    a = ap.parse_args()
    if a.v3:
        V3, W = True, W_V3
        F.W = W
    dict(sample=sample_v3 if a.v3 else sample, fetch=lambda: fetch(a.procs), features=lambda: features(max(a.procs, 16)))[a.step]()
