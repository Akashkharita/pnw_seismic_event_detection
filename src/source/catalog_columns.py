"""Source-type columns for the v3 catalogue su: no hard rockfall / avalanche label (the seismic shape cannot tell them
apart, C78-C81 and the template and snow tests), but a continuous score, the cluster, independent infrasound evidence
and weather context, each with its coverage stated.

All su (catalog_v3.csv, 447,620):
  loc_ok, loc_spread_km, surf_elev_km, d_summit_km, sector   v3 location (onset_median, else a4); loc_ok = located, at
                                                             least 2 methods agreeing within LOC_SPREAD_KM
  snow72_p, rain72_p, tmax24_p, wind24_p                     ERA5 seasonal anomaly percentiles (snow_location.Clim)
  after_new_snow                                             snow72_p > 2/3 and snow72 >= NEW_SNOW_CM
  storm_now                                                  wind24_p > 0.9 or snow24 >= STORM_SNOW_CM: noisy hours;
                                                             shape features and weather responses are suspect then
  in_pool, pool_w                                            isolated tier A/B su with snr3 >= 18 dB (the clustering
                                                             pool, su_cluster.sample_v3); pool_w = pool / sample events
                                                             in that year, to turn sample shares into pool counts
Clustering sample su (34,231):
  fall_score     0-1, logistic regression on the references: falls and flows (rockfall, snow avalanche, ice fall,
                 debris flow) vs icequake and summit LF, on the path/site-corrected source features
  src_cluster    k = 4 KMeans (noimp), named
  tmpl_fall      shape-envelope template score above the median of the avalanche references (envelope_templates)
Infrasound sample (catalog_infra, since Jul 2020, 2,245 su): infra_fire = the C79 arrival rule fired

  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/catalog_columns.py
Out: W/catalog_columns.parquet, W/catalog_columns.json (definitions, coverage)
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy.interpolate import RegularGridInterpolator

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(REPO, "src", "trends"))
import path_site as P                                          # noqa: E402
import snow_location as SL                                     # noqa: E402
from source_blind import fit_score                             # noqa: E402

CAT = "/data/wsd01/ak287/catalog_v3/catalog_v3.csv"
AMPS = "/data/wsd01/ak287/catalog_v3/amps_v3.parquet"
LOC = "/data/wsd01/ak287/locate_v3/days"
INFRA = os.path.join(REPO, "data", "subtype", "catalog_infra.csv")
LONG_PRE, LONG_POST = 120, 600                                 # feasibility.LONG_PRE / LONG_POST (isolation window)
MIN_SNR3, ISO_DB = 18.0, 6.0                                   # su_cluster
LOC_SPREAD_KM, NEW_SNOW_CM, STORM_SNOW_CM = 2.0, 10.0, 15.0
MM = ["rockfall", "snow avalanche", "ice fall", "debris flow"]
NAMES = {0: "long, peaks out of order", 1: "medium, tidy", 2: "slow build-up, long", 3: "short source, grows with distance"}


def _loc(d):
    f = os.path.join(LOC, d, "locations.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 10:
        return None
    return pd.read_csv(f, usecols=lambda c: c in ("id", "onset_median_spread_km", "onset_median_n_methods"))


def pool_ids(C):
    """The clustering pool: isolated tier A/B su with snr3 >= MIN_SNR3 (su_cluster.sample_v3)."""
    a = pd.read_parquet(AMPS, columns=["id", "snr_db"])
    C = C.copy(); C["snr3"] = C.id.map(a.groupby("id").snr_db.apply(lambda v: np.median(np.sort(v.values)[-3:])))
    C = C.sort_values("t").reset_index(drop=True)
    t = C.t.values.astype("datetime64[s]").astype(np.int64); snr = C.snr3.fillna(0).values
    lo = np.searchsorted(t, t - LONG_PRE); hi = np.searchsorted(t, t + LONG_POST, side="right")
    cand = np.where(C.tier.isin(["A", "B"]).values & (snr >= MIN_SNR3))[0]
    iso = np.zeros(len(C), bool)
    for i in cand:
        j = np.r_[lo[i]:i, i + 1:hi[i]]
        iso[i] = not (len(j) and (snr[j] >= snr[i] - ISO_DB).any())
    return set(C.id[iso & (C.label == "su").values]), C.set_index("id").snr3


def main():
    W = P.W
    C = pd.read_csv(CAT, usecols=["event_id", "onset_utc", "tier", "label", "n_sta", "lat", "lon", "M", "loc_basis"])
    C["id"] = "v2_" + C.event_id.astype(str); C["t"] = pd.to_datetime(C.onset_utc, utc=True)
    pool, snr3 = pool_ids(C)
    D = C[C.label == "su"].drop(columns=["event_id", "onset_utc", "label"]).reset_index(drop=True)
    D["snr3"] = D.id.map(snr3).round(1)
    print("su", len(D), "pool", len(pool), flush=True)

    # location
    with Pool(16) as p:
        G = pd.concat([x for x in p.imap(_loc, sorted(os.listdir(LOC)), chunksize=20) if x is not None]).drop_duplicates("id")
    D = D.merge(G.rename(columns={"onset_median_spread_km": "loc_spread_km", "onset_median_n_methods": "loc_n_methods"}), on="id", how="left")
    located = (D.loc_basis == "catalog") & D.lat.notna()
    D["loc_ok"] = located & (D.loc_n_methods >= 2) & (D.loc_spread_km <= LOC_SPREAD_KM)
    Z = np.load(SL.DEM); f = RegularGridInterpolator((Z["lats"], Z["lons"]), Z["z"], bounds_error=False)
    D["surf_elev_km"] = np.where(located, f(np.c_[D.lat.fillna(0), D.lon.fillna(0)]) / 1000, np.nan).round(3)
    from sectors import sector
    sec, r = sector(D.lat.to_numpy(float), D.lon.to_numpy(float))
    D["sector"] = np.where(located, sec, None); D["d_summit_km"] = np.where(located, r, np.nan).round(2)

    # weather
    w = SL.weather(); Cl = SL.Clim(w)
    D = SL.add_pct(D, w, Cl)
    D["after_new_snow"] = (D.snow72_p > 2 / 3) & (D.snow72 >= NEW_SNOW_CM)
    D["storm_now"] = (D.wind24_p > 0.9) | (D.snow24 >= STORM_SNOW_CM)
    print("weather done", flush=True)

    # pool and weights
    D["in_pool"] = D.id.isin(pool)
    S = pd.read_parquet(os.path.join(W, "source_features.parquet"))
    D["year"] = D.t.dt.year
    n_pool = D[D.in_pool].groupby("year").size(); n_samp = D[D.id.isin(S.id)].groupby("year").size()
    D["pool_w"] = np.where(D.id.isin(S.id), D.year.map(n_pool / n_samp), np.nan)

    # source columns on the sample
    sets = json.load(open(os.path.join(W, "source_tests_honest.json")))["sets"]; cols = sets["all_ok"]
    Fr = pd.read_parquet(os.path.join(W, "ref_features.parquet"))
    tr = Fr[Fr.cls.isin(MM + ["icequake", "summit LF"])]
    S["fall_score"] = (1 / (1 + np.exp(-fit_score(tr, S, cols, MM)))).round(3)
    K = pd.read_csv(os.path.join(W, "cluster", "labels_all_ok_noimp_k4.csv")).rename(columns={"cluster": "src_cluster"})
    T = pd.read_parquet(os.path.join(W, "templates", "scan.parquet"))
    thr = json.load(open(os.path.join(W, "templates", "scan.json")))["shape_snow avalanche"]["threshold"]
    T["tmpl_fall"] = T["shape_snow avalanche"] > thr
    D = D.merge(S[["id", "fall_score"]], on="id", how="left").merge(K, on="id", how="left").merge(T[["id", "tmpl_fall"]], on="id", how="left")
    D["src_cluster_name"] = D.src_cluster.map(NAMES)

    # infrasound (catalog_infra used the v2 catalogue: match on onset time)
    I = pd.read_csv(INFRA, usecols=["t_onset", "fires", "n_infra"]); I["t"] = pd.to_datetime(I.t_onset, utc=True, format="ISO8601")
    m = pd.merge_asof(I.sort_values("t"), D[["id", "t"]].sort_values("t").rename(columns={"t": "tv3"}), left_on="t", right_on="tv3",
                      direction="nearest", tolerance=pd.Timedelta("60s"))   # v2 and v3 onsets differ by up to ~30 s
    m = m.dropna(subset=["id"]).drop_duplicates("id")
    D = D.merge(m[["id", "fires"]].rename(columns={"fires": "infra_fire"}), on="id", how="left")
    print("infrasound matched", len(m), "of", len(I), flush=True)

    keep = ["id", "t", "tier", "M", "n_sta", "snr3", "lat", "lon", "loc_basis", "loc_ok", "loc_spread_km", "loc_n_methods", "surf_elev_km",
            "d_summit_km", "sector", "snow72", "snow24", "rain72", "tmax24", "wind24", "snow72_p", "rain72_p", "tmax24_p", "wind24_p",
            "after_new_snow", "storm_now", "in_pool", "pool_w", "fall_score", "src_cluster", "src_cluster_name", "tmpl_fall", "infra_fire"]
    D = D[keep]; D.to_parquet(os.path.join(W, "catalog_columns.parquet"), index=False)
    cov = dict(n_su=len(D), loc_ok=int(D.loc_ok.sum()), in_pool=int(D.in_pool.sum()), fall_score=int(D.fall_score.notna().sum()),
               infra=int(D.infra_fire.notna().sum()), infra_fire=int(D.infra_fire.fillna(False).astype(bool).sum()),
               after_new_snow=round(float(D.after_new_snow.mean()), 3), storm_now=round(float(D.storm_now.mean()), 3),
               fall_score_gt_0p5=round(float((D.fall_score > 0.5).sum() / D.fall_score.notna().sum()), 3))
    json.dump(dict(coverage=cov, doc=__doc__), open(os.path.join(W, "catalog_columns.json"), "w"), indent=1)
    print(json.dumps(cov, indent=1)); print("ALL_DONE")


if __name__ == "__main__":
    main()
