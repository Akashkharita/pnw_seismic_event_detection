"""PhD physics lab, E3b (5 Dec 2026): is the late high-frequency gain of avalanches a moving-source signature?

physics_classify.py: snow avalanches gain 8-16 Hz energy after their peak (evo_816_24 +2.1 dB), rock falls lose it
(-2.0 dB). A source that slides downhill comes closer to the stations ahead of it, so less high frequency is lost on the
way late in the event: evo should rise with 'approach' = distance from the start point minus distance from a point
APPROACH_KM down the steepest-descent path (moving_source.descent). Stations behind the flow should see the opposite.
A fixed source (point sources: summit LF, icequakes) gives the control: same geometry, no motion -> no slope.
Test: per group, OLS evo_816_24 ~ C(id) + approach_km + d_km + snr_db over stations with SNR >= 15 (within-event slope,
dB per km of approach); also the per-event Spearman of evo vs approach.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/approach_test.py
Out: W/physics_lab/approach.{parquet,json}
"""
import os, sys, json, math
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402
W = P.W; O = os.path.join(W, "physics_lab"); ES = os.path.join(W, "env_store")
APPROACH_KM = 1.5


def one(r):
    import moving_source as MS
    H = MS.dem()
    try:
        p = MS.descent(H, r["lat"], r["lon"], max_km=APPROACH_KM + 0.1)
    except Exception:
        return []
    if p.s_km.max() < 0.5:
        return []
    end = p.iloc[int(np.argmin(np.abs(p.s_km - min(APPROACH_KM, p.s_km.max()))))]
    z = np.load(os.path.join(ES, f"{r['id']}.npz"))
    k = 111.32 * math.cos(math.radians(46.85)); out = []
    for i in range(len(z["sta"])):
        d0 = math.hypot((z["lat"][i] - p.lat[0]) * 110.57, (z["lon"][i] - p.lon[0]) * k)
        d1 = math.hypot((z["lat"][i] - end.lat) * 110.57, (z["lon"][i] - end.lon) * k)
        out.append(dict(id=r["id"], sta=str(z["sta"][i]), cha=str(z["cha"][i]), approach_km=d0 - d1, path_km=float(end.s_km)))
    return out


def main():
    import statsmodels.formula.api as smf
    from scipy.stats import spearmanr
    E = pd.read_csv(os.path.join(ES, "events.csv")); E = E[[os.path.exists(os.path.join(ES, f"{i}.npz")) for i in E.id]]
    with Pool(16) as p:
        A = pd.DataFrame([x for y in p.map(one, E.to_dict("records"), chunksize=8) for x in y])
    S = pd.read_parquet(os.path.join(O, "stations.parquet")).merge(A, on=["id", "sta", "cha"])
    S = S[(S.snr_db >= 15)].dropna(subset=["evo_816_24"])
    S.to_parquet(os.path.join(O, "approach.parquet"), index=False)
    res = {}
    for g, d in S.groupby("group"):
        if d.id.nunique() < 5:
            continue
        m = smf.ols("evo_816_24 ~ C(id) + approach_km + d_km + snr_db", d).fit()
        rho = [spearmanr(e.evo_816_24, e.approach_km)[0] for _, e in d.groupby("id") if len(e) >= 4 and e.approach_km.std() > 0]
        res[g] = dict(n_ev=int(d.id.nunique()), n=len(d), slope_db_per_km=round(float(m.params["approach_km"]), 2),
                      ci=[round(float(x), 2) for x in m.conf_int().loc["approach_km"]], p=round(float(m.pvalues["approach_km"]), 4),
                      rho_median=round(float(np.nanmedian(rho)), 2) if rho else None, approach_sd=round(float(d.approach_km.std()), 2))
        print(g, res[g], flush=True)
    json.dump(res, open(os.path.join(O, "approach.json"), "w"), indent=1)
    print("APP_DONE", flush=True)


if __name__ == "__main__":
    main()
