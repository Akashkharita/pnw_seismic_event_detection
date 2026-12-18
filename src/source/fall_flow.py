"""Fall vs flow flag for mass-movement-like su, 2020+ (4 Dec 2026).

Rule from the cleaned Rainier references (src/source/rock_aval_clean.py, infrasound per reference in the 4 Dec check):
rock / ice falls are often heard on infrasound (9 of 15), avalanches and debris flows never (0 of 26); silent falls are
short. So:
  fall (heard)    peak rule fires (>= 3 sites, qs_check.fires) AND >= 1 array detects it with infrapy F-stat from the
                  source direction (infra_fstat.py; false rate of the pair 0.3% on shifted windows)
  fall (short)    not heard, nearest-station duration < DUR_S
  flow            not heard, duration >= DUR_S
Duration: as rock_aval_clean.measure (1-20 Hz 2-s RMS above max(1/4 peak, 2x noise) at the nearest station), on the
clustering waveforms (cluster_v3/wave_multi, window from catalog onset - 120 s). DUR_S = 30 s was read off the same
21 references, so the reference agreement is optimistic; the season check below is independent of it.
Population: clustering-sample su (source_scoring) with tier_A 'mass-movement-like', 2020+, in the infrasound scan.
Steps
  prep      -> W/fall_flow/events.csv (id, kind, cls, lat, lon, t0, s_t) for infra_fstat fetch / beam:
              FSTAT_OUT=W/fall_flow FSTAT_EVENTS=W/fall_flow/events.csv python src/subtype/infra_fstat.py fetch (surface)
              FSTAT_OUT=... OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 python src/subtype/infra_fstat.py beam (infrapy env)
  classify  durations, heard, flag; shares overall, by month, by year, by elevation / distance from the summit; the same
            rule on the references (agreement, optimistic)
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/fall_flow.py prep|classify
Out: W/fall_flow/{events.csv, sites.parquet, flags.parquet, result.json}
"""
import os, sys, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import path_site as P                                          # noqa: E402
W = P.W
O = os.path.join(W, "fall_flow")
IS = "/data/wsd01/ak287/subtype/infra_scan"
DUR_S, MIN_YEAR = 30.0, 2020


def population():
    S = pd.read_parquet(os.path.join(W, "scoring", "scores.parquet"))
    S = S[(pd.to_datetime(S.t, utc=True).dt.year >= MIN_YEAR) & (S.tier_A == "mass-movement-like")]
    I = pd.read_parquet(os.path.join(IS, "direct", "events.parquet"), columns=["id", "lat", "lon", "t_onset", "surf_elev_km"])
    return S.merge(I, on="id")


def prep():
    os.makedirs(O, exist_ok=True)
    S = population()
    A = pd.read_parquet(os.path.join(IS, "direct", "arrivals.parquet"), columns=["id", "s_t"]).drop_duplicates("id").set_index("id").s_t
    S = S[S.id.isin(A.index)]
    E = pd.DataFrame(dict(id=S.id, kind="mm", cls="su", lat=S.lat, lon=S.lon, t0=pd.to_datetime(S.t_onset, utc=True), s_t=S.id.map(A)))
    E.to_csv(os.path.join(O, "events.csv"), index=False)
    print(len(E), "mass-movement-like su 2020+ with infrasound", flush=True)


def _dur(a):
    import rock_aval_clean as RA
    eid, sta = a
    p = os.path.join(P.CL, "wave_multi", f"{eid}.npz")
    if not os.path.exists(p):
        return dict(id=eid)
    r = pd.Series(dict(id=eid, wdir=os.path.join(P.CL, "wave_multi"), near_sta=sta))
    try:
        return RA.measure(r)
    except Exception:
        return dict(id=eid)


def classify():
    import qs_check as QC
    E = pd.read_csv(os.path.join(O, "events.csv")); Sx = pd.read_parquet(os.path.join(O, "sites.parquet"))
    G = population().set_index("id").loc[E.id]
    F = pd.read_parquet(os.path.join(W, "source_features.parquet"), columns=["id", "near_sta"]).set_index("id").near_sta
    with Pool(16) as pool:
        D = pd.DataFrame(pool.map(_dur, [(i, F.get(i)) for i in E.id], chunksize=8)).set_index("id")
    A = pd.read_parquet(os.path.join(IS, "direct", "arrivals.parquet")); A = A[A.id.isin(E.id)]
    g = Sx.groupby("id")
    out = {}
    for sh in [0.0, 100.0, 140.0, 180.0]:
        pk = QC.fires(A, sh).reindex(E.id).fillna(False).values
        fk = ((g[f"det_{sh:.0f}"].sum() >= 1) & (g.size() >= 3)).reindex(E.id).fillna(False).values
        out[sh] = pk & fk
    X = G.join(D[["dur_s", "rise_s", "hf_db", "d_km", "sta"]])
    X["heard"] = out[0.0]; X["heard_shifted"] = np.mean([out[s] for s in (100.0, 140.0, 180.0)], 0)
    X["flag"] = np.where(X.heard, "fall (heard)", np.where(X.dur_s.isna(), "no duration", np.where(X.dur_s < DUR_S, "fall (short)", "flow")))
    X["month"] = pd.to_datetime(X.t, utc=True).dt.month; X["year"] = pd.to_datetime(X.t, utc=True).dt.year
    X.reset_index().to_parquet(os.path.join(O, "flags.parquet"), index=False)
    ok = X[X.flag != "no duration"]
    res = dict(n=len(X), n_ok=len(ok), share=ok.flag.value_counts(normalize=True).round(3).to_dict(),
               heard=round(float(X.heard.mean()), 4), heard_shifted=round(float(X.heard_shifted.mean()), 4))
    season = {"Dec-Apr": [12, 1, 2, 3, 4], "May-Jun": [5, 6], "Jul-Oct": [7, 8, 9, 10], "Nov": [11]}
    res["by_season"] = {k: dict(n=int(ok.month.isin(v).sum()), **ok[ok.month.isin(v)].flag.value_counts(normalize=True).round(3).to_dict()) for k, v in season.items()}
    res["by_month_flow"] = ok.groupby("month").flag.apply(lambda f: round(float((f == "flow").mean()), 3)).to_dict()
    res["by_month_fall_heard"] = ok.groupby("month").flag.apply(lambda f: round(float((f == "fall (heard)").mean()), 3)).to_dict()
    res["by_year"] = {int(y): dict(n=len(d), **d.flag.value_counts(normalize=True).round(3).to_dict()) for y, d in ok.groupby("year")}
    ok = ok.assign(elev=pd.cut(ok.surf_elev_km, [0, 2.5, 3.2, 5]))
    res["by_elev"] = {str(k): dict(n=len(d), **d.flag.value_counts(normalize=True).round(3).to_dict()) for k, d in ok.groupby("elev")}
    res["median_by_flag"] = ok.groupby("flag")[["dur_s", "rise_s", "hf_db", "M", "surf_elev_km", "d_summit_km"]].median().round(2).to_dict()
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    for k, v in res.items():
        print(k, v, flush=True)
    print("FF_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("step", choices=["prep", "classify"]); a = ap.parse_args()
    dict(prep=prep, classify=classify)[a.step]()
