"""The final Mount Rainier event catalog, 2010-2025: one row per event with time, label and confidence, network,
location and its uncertainty, magnitude, PNSN match and quality flags. Column definitions: data/catalog/README.md.

Inputs (all built earlier in the pipeline)
  catalog_v2/events.csv              association: time, detecting stations
  final/labels.pkl                   final labels, probabilities, blast score, far-quake flag (src/retrain/final_labels.py)
  lf/lf_all.csv                      lf_pct of su with >= 8 stations (src/retrain/lf_score.py)
  locate/days/<d>/locations.csv      locations (src/locate), uncert.csv: bootstrap radii (src/locate/uncert.py);
  locate/uncert/calibration.csv      k90 per method (raw 90% radius x k90 = honest 90% radius, su references)
  magnitude/magnitudes.parquet       magnitude (src/magnitude/magnitude.py)
  trends/amps.parquet                LO2 amplitude (stable size for trend work)
  validate/matches_pnsn.csv, matches_comcat.csv   PNSN analyst matches
  station_qc/lo2_noisy_days.csv, trends/vote_months.csv, trends drift_review.events   quality flags

  ~/miniconda3/envs/surface/bin/python src/catalog/final_catalog.py
Out: /data/wsd01/ak287/final/catalog.parquet, catalog.csv.gz; data/catalog/summary.txt
"""
import os, sys, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(HERE, "..", "trends"))
LOC = "/data/wsd01/ak287/locate/days"
OUT = "/data/wsd01/ak287/final"
SUMMIT = (46.85194, -121.76009)
ERAS = [("2010-01-01", "2010-17: 8-10 stations"), ("2017-12-23", "2018-20: + PR01-05"), ("2020-08-25", "2020-22: + CC stations near the summit"),
        ("2022-09-25", "2022-25: + far CC stations")]
UNCERTAIN = 0.5                       # label margin (top - second probability) below which a label is flagged uncertain


def one_day(d):
    f, u = os.path.join(LOC, d, "locations.csv"), os.path.join(LOC, d, "uncert.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 10:
        return None
    keep = ["id", "onset_median_lat", "onset_median_lon", "onset_median_n_methods", "onset_median_spread_km", "onset_median_methods",
            "a4_lat", "a4_lon", "a4_n_sta", "a4_gap_deg"]
    x = pd.read_csv(f, usecols=lambda c: c in keep)
    for c in keep:
        if c not in x:
            x[c] = np.nan
    if os.path.exists(u) and os.path.getsize(u) > 10:
        y = pd.read_csv(u, usecols=lambda c: c in ("id", "onset_median_u50_km", "onset_median_u90_km", "a4_u50_km", "a4_u90_km"))
        x = x.merge(y, on="id", how="left")
    return x


def sector(lat, lon):
    from sectors import sector as s
    return s(lat, lon)


def main():
    os.makedirs(os.path.join(REPO, "data", "catalog"), exist_ok=True)
    C = pd.read_csv(os.path.join(REPO, "data", "catalog_v2", "events.csv"), usecols=["event_id", "t", "t_first", "stations"])
    C["id"] = "v2_" + C.event_id.astype(str)
    L = pd.read_pickle(os.path.join(OUT, "labels.pkl"))
    E = L.merge(C[["id", "t", "t_first", "stations"]], on="id", how="left")
    E["t_onset"] = pd.to_datetime(E.t_first, utc=True, format="ISO8601")
    E["t_catalog"] = pd.to_datetime(E.t, utc=True, format="ISO8601")
    P = E[["p_eq", "p_px", "p_su"]].to_numpy()
    srt = np.sort(P, axis=1)
    E["margin"] = (srt[:, -1] - srt[:, -2]).round(4)
    E["label_uncertain"] = E.margin < UNCERTAIN

    lf = pd.read_csv("/data/wsd01/ak287/lf/lf_all.csv", usecols=["id", "lf_pct"])
    E = E.merge(lf, on="id", how="left")
    from su_budget import seen_mask
    E["in_training"] = seen_mask(E.t_catalog.astype("int64").to_numpy() / 1e9)

    # network
    E["n_det"] = E.stations.fillna("").map(lambda s: len(s.split(",")) if s else 0)
    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet", columns=["id", "station", "amp", "snr_db"])
    A["station"] = A.station.astype(str)
    # SNR ties (0.1 dB rounding) broken by amplitude, then station name: the default sort is not stable (15 Nov 2026)
    top = A.sort_values(["snr_db", "amp", "station"], kind="stable").drop_duplicates("id", keep="last").set_index("id")
    E["top_station"] = E.id.map(top.station)
    lo2 = A[A.station == "UW.LO2"].set_index("id")
    E["la_LO2"] = np.log10(E.id.map(lo2.amp).astype(float)).round(3)
    E["snr_LO2_db"] = E.id.map(lo2.snr_db).round(1)
    del A, top, lo2

    # location: onset_median, else a4; radii scaled by k90 (su calibration)
    with Pool(16) as p:
        G = pd.concat([x for x in p.imap(one_day, sorted(os.listdir(LOC)), chunksize=20) if x is not None], ignore_index=True).drop_duplicates("id")
    k = pd.read_csv("/data/wsd01/ak287/locate/uncert/calibration.csv")
    k = k[k.cls == "su"].set_index("method").k90
    om = G.onset_median_lat.notna()
    G["lat"] = np.where(om, G.onset_median_lat, G.a4_lat)
    G["lon"] = np.where(om, G.onset_median_lon, G.a4_lon)
    G["loc_method"] = np.where(om, "onset_median", np.where(G.a4_lat.notna(), "a4", None))
    G["u50_km"] = np.where(om, G.get("onset_median_u50_km"), G.get("a4_u50_km"))
    G["u90_km"] = np.where(om, G.get("onset_median_u90_km") * k["onset_median"], G.get("a4_u90_km") * k["a4"])
    G = G.rename(columns={"onset_median_n_methods": "loc_n_methods", "onset_median_spread_km": "loc_spread_km",
                          "onset_median_methods": "loc_methods", "a4_gap_deg": "gap_deg", "a4_n_sta": "loc_n_sta"})
    E = E.merge(G[["id", "lat", "lon", "loc_method", "loc_n_methods", "loc_spread_km", "loc_methods", "u50_km", "u90_km", "gap_deg", "loc_n_sta"]],
                on="id", how="left")
    x = (E.lon - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0])); y = (E.lat - SUMMIT[0]) * 110.57
    E["d_summit_km"] = np.hypot(x, y).round(2)
    E["azimuth_deg"] = (np.degrees(np.arctan2(x, y)) % 360).round(0)
    E["sector"], _ = sector(E.lat, E.lon)

    # magnitude
    M = pd.read_parquet("/data/wsd01/ak287/magnitude/magnitudes.parquet", columns=["id", "M", "M_unc", "n_mag", "loc_basis", "r_near_km"])
    E = E.merge(M.rename(columns={"loc_basis": "mag_loc_basis", "r_near_km": "mag_r_near_km"}), on="id", how="left")
    S = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet", columns=["id", "S"])
    E = E.merge(S, on="id", how="left")

    # PNSN analyst matches
    pn = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False, usecols=["evid", "etype", "cat_id"]).dropna(subset=["cat_id"])
    pn = pn.drop_duplicates("cat_id").rename(columns={"cat_id": "id", "evid": "pnsn_evid", "etype": "pnsn_type"})
    cc = pd.read_csv("/data/wsd01/ak287/validate/matches_comcat.csv", low_memory=False, usecols=["id", "mag", "magType", "cat_id"]).dropna(subset=["cat_id"])
    cc = cc.drop_duplicates("cat_id").rename(columns={"cat_id": "cid", "id": "comcat_id", "mag": "comcat_mag", "magType": "comcat_magtype"})
    E = E.merge(pn, on="id", how="left").merge(cc, left_on="id", right_on="cid", how="left").drop(columns="cid")

    # quality flags
    noisy = pd.read_csv(os.path.join(REPO, "data", "station_qc", "lo2_noisy_days.csv")).set_index("day").above_db > 5
    E["lo2_hum_day"] = E.day.astype(str).str[:10].map(noisy).fillna(False).astype(bool)
    vm = pd.read_csv(os.path.join(REPO, "data", "trends", "vote_months.csv"))
    bad = set(vm.month[(vm.station == "UW.RCS") & (vm.n >= 30) & (vm.su < 0.75)])
    E["rcs_degraded"] = E.day.astype(str).str[:7].isin(bad)
    E["network_era"] = None
    for a, name in ERAS:
        E.loc[E.t_onset >= pd.Timestamp(a, tz="UTC"), "network_era"] = name
    from drift_review import events
    T, _ = events()
    E["trend_usable"] = E.id.isin(set(T.id)) & ~E.in_training & ~E.lo2_hum_day & ~E.rcs_degraded

    cols = ["id", "t_onset", "t_catalog", "day", "local_hour", "weekday",
            "label", "p_su", "p_eq", "p_px", "conf", "margin", "label_uncertain", "p_blast", "far_quake", "lf_pct", "in_training",
            "n_sta", "n_det", "n_snr10", "stations", "top_station", "top_d_summit",
            "lat", "lon", "loc_method", "loc_n_methods", "loc_methods", "loc_spread_km", "u50_km", "u90_km", "gap_deg", "loc_n_sta",
            "d_summit_km", "azimuth_deg", "sector",
            "M", "M_unc", "n_mag", "mag_loc_basis", "mag_r_near_km", "S", "la_LO2", "snr_LO2_db",
            "pnsn_evid", "pnsn_type", "comcat_id", "comcat_mag", "comcat_magtype",
            "network_era", "lo2_hum_day", "rcs_degraded", "trend_usable"]
    E = E[cols].rename(columns={"top_d_summit": "top_station_d_summit_km"}).sort_values("t_onset").reset_index(drop=True)
    for c in ["lat", "lon"]:
        E[c] = E[c].round(5)
    for c in ["u50_km", "u90_km", "loc_spread_km", "M", "M_unc", "mag_r_near_km", "S", "top_station_d_summit_km"]:
        E[c] = E[c].astype(float).round(3)
    E.to_parquet(os.path.join(OUT, "catalog.parquet"), index=False)
    E.to_csv(os.path.join(OUT, "catalog.csv.gz"), index=False)

    T = [f"events {len(E):,}  ({E.t_onset.min():%Y-%m-%d} to {E.t_onset.max():%Y-%m-%d}); columns {len(E.columns)}",
         "labels: " + json.dumps(E.label.value_counts().to_dict()),
         f"label uncertain (margin < {UNCERTAIN}): {E.label_uncertain.mean():.1%}; in v13 training: {E.in_training.mean():.1%}",
         f"located: {E.lat.notna().mean():.1%} (su {E[E.label == 'su'].lat.notna().mean():.1%}); methods " + json.dumps(E.loc_method.value_counts().to_dict()),
         f"median 90% radius: {E.u90_km.median():.1f} km; magnitude: {E.M.notna().mean():.1%}, median M by label " +
         json.dumps(E.groupby("label").M.median().round(2).to_dict()),
         f"PNSN matched: {E.pnsn_evid.notna().sum():,}; ComCat matched: {E.comcat_id.notna().sum():,}; trend_usable: {E.trend_usable.sum():,}",
         "null share per column: " + json.dumps(E.isna().mean().round(3)[E.isna().mean() > 0].to_dict())]
    open(os.path.join(REPO, "data", "catalog", "summary.txt"), "w").write("\n".join(T) + "\n")
    print("\n".join(T))


if __name__ == "__main__":
    main()
