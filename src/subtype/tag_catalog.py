"""Tag high-confidence snow avalanches in the catalog (ledger C82, from C81).

Events: catalog su within CAND_KM of the Rainier summit, located, M_MIN <= M <= M_MAX (smaller events are mostly below
the ~18 dB where typing holds, C73; larger "su" are regional earthquakes or glitches). Waveforms and features exactly as
apply.py (same window, stations and feature code; the 500 apply.py candidates are reused from cand_multi).
Model: the C81 random forest (references v2, rock/ice fall merged, long + multi-station features).

High-confidence avalanche = all of
  called snow avalanche with p >= P_MIN   (C81: ~59% right vs ~29% below)
  month Nov-May (Pacific)                 (58 of 59 reference avalanches; removes ~40% of the false calls)
  clean_db >= SNR_MIN                     (C73: typing holds to ~18 dB)
  no infrasound arrival (C79 rule)        (rock/ice falls fire 11/18, avalanches 0/13; only testable since Jul 2020)
Expected share really avalanches ~70% (C81 mix; higher at M < 1 where rock/ice falls are rarer, C80).

  ~/miniconda3/envs/surface/bin/python src/subtype/tag_catalog.py select|fetch|features|tag
Out: W/tag/events.csv, W/tag/features.csv, data/subtype/avalanche_tags.csv, avalanche_tags.txt
"""
import os, sys, argparse
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import feasibility as F
import apply as A
import infrasound as I
import catalog_infra as CI
from aval_false_alarm import fit_predict, MERGE

A.SUB = "cand_multi"
A.IN_CSV, A.FEAT_CSV = "tag/events.csv", "tag/features.csv"
CAND_KM, M_MIN, M_MAX = 10.0, 0.5, 3.0
P_MIN, SNR_MIN, SEASON = 0.6, 18.0, {11, 12, 1, 2, 3, 4, 5}
AVAL = "snow avalanche"
OUT = os.path.join(F.REPO, "data", "subtype")


def select():
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet",
                        columns=["id", "t_onset", "label", "M", "d_summit_km", "lat", "lon", "n_sta", "pnsn_type", "top_station"])
    C = C[(C.label == "su") & (C.d_summit_km <= CAND_KM) & C.lat.notna() & C.M.between(M_MIN, M_MAX)]
    out = pd.DataFrame(dict(id=C.id, t0=C.t_onset, t1=C.t_onset, t_onset=C.t_onset, lat=C.lat, lon=C.lon, M=C.M, n_sta=C.n_sta,
                            pnsn_type=C.pnsn_type, d_summit_km=C.d_summit_km, volcano="Rainier", top_station=C.top_station))
    os.makedirs(os.path.join(F.W, "tag"), exist_ok=True)
    out.to_csv(os.path.join(F.W, A.IN_CSV), index=False)
    print(len(out), "events, M", M_MIN, "to", M_MAX)


def tag():
    V = pd.read_csv(os.path.join(F.W, "features_v2.csv"))
    V["cls"] = V.cls.replace(MERGE)
    X = pd.read_csv(os.path.join(F.W, A.FEAT_CSV)).merge(pd.read_csv(os.path.join(F.W, A.IN_CSV)), on="id")
    X["pred"], X["p_pred"] = fit_predict(V, X)
    X["month"] = pd.to_datetime(X.t0, utc=True, format="ISO8601").dt.tz_convert("US/Pacific").dt.month
    pre = X.pred.eq(AVAL) & (X.p_pred >= P_MIN) & X.month.isin(SEASON) & (X.clean_db >= SNR_MIN)

    # infrasound for the survivors since Jul 2020: reuse catalog_infra files, fetch the missing ones
    late = pre & (pd.to_datetime(X.t0, utc=True, format="ISO8601") >= I.T_START)
    S = pd.read_csv(os.path.join(I.D, "stations.csv"), dtype={"loc": str}, keep_default_na=False)
    S["start"] = pd.to_datetime(S.start, utc=True); S["end"] = pd.to_datetime(S.end, utc=True)
    S["lat"] = S.lat.astype(float); S["lon"] = S.lon.astype(float)
    import threading, relabel_stream
    relabel_stream.IRIS_LOCK = threading.Semaphore(4)
    infra = {}
    for r in X[late].to_dict("records"):
        CI.fetch_one(r, S)
        infra[r["id"]] = CI.judge(os.path.join(CI.D, f"{r['id']}.npz"))
    X["infra"] = [("fires" if infra[i]["fires"] else "quiet") if infra.get(i) else ("untestable" if i in infra else "")
                  for i in X.id]
    X["aval_hc"] = pre & X.infra.ne("fires")

    keep = ["id", "t0", "M", "lat", "lon", "d_summit_km", "clean_db", "pred", "p_pred", "month", "infra", "aval_hc"]
    X[keep].to_csv(os.path.join(OUT, "avalanche_tags.csv"), index=False)
    H = X[X.aval_hc]
    year = pd.to_datetime(H.t0, utc=True, format="ISO8601").dt.year
    L = [f"{len(X)} catalog su typed (within {CAND_KM:.0f} km, M {M_MIN}-{M_MAX}, located, waveforms ok)",
         f"called snow avalanche: {X.pred.eq(AVAL).sum()}",
         f"  + p >= {P_MIN}: {(X.pred.eq(AVAL) & (X.p_pred >= P_MIN)).sum()}",
         f"  + Nov-May and clean_db >= {SNR_MIN:.0f}: {pre.sum()}",
         f"  + no infrasound arrival: {X.aval_hc.sum()} high-confidence avalanches "
         f"(infrasound since Jul 2020: {X.infra.eq('quiet').sum()} quiet, {X.infra.eq('fires').sum()} fired -> dropped, "
         f"{X.infra.eq('untestable').sum()} untestable)",
         "\nhigh-confidence avalanches by water year (Oct-Sep, named by end year)",
         (year + (pd.to_datetime(H.t0, utc=True, format="ISO8601").dt.month >= 10)).value_counts().sort_index().to_string(),
         "\nby month", H.month.value_counts().reindex(sorted(SEASON, key=lambda m: (m < 11, m)), fill_value=0).to_string(),
         "\nby M", pd.cut(H.M, [0.5, 1, 1.5, 3]).value_counts().sort_index().to_string()]
    open(os.path.join(OUT, "avalanche_tags.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["select", "fetch", "features", "tag"])
    dict(select=select, fetch=A.fetch, features=A.features, tag=tag)[ap.parse_args().step]()
