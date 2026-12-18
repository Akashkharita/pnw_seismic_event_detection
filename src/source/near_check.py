"""Why are near sources (0-4 km) predicted too loud at 4-8 Hz? Source step 1 follow-up (30 Nov 2026).

Two candidate causes, tested on the su held-out check of path_site.fit2 (eq site terms, no gain terms):
  height     path_site uses map (epicentral) distance. su sit high on the cone (summit 4.39 km) and stations lower
             (1.6-3.4 km), so at short range the true source-station distance is much larger. R3 = sqrt(epi^2 + dz^2),
             source height from the DEM (src/locate/locators.py, surfcat tiles) at the event location.
  location   catalog location error (onset_median_spread_km, the spread of the onset methods, locate_v3): if the misfit
             is location error, it grows with the spread.
For each band: held-out residual by distance bin with epicentral R vs R3 (model refitted with each), and with R3, the
near-bin residual split by location spread.
  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/surface/bin/python src/source/near_check.py
Out: /data/wsd01/ak287/source/near_check.json, event_loc.parquet (id, src_elev_km, loc_spread_km, n_methods)
"""
import os, sys, glob, json
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "locate"))
import path_site as P                                          # noqa: E402

EDGES = np.array([0, 2, 3, 4, 6, 8, 11, 15, 20, 30])


def _day(f):
    d = pd.read_csv(f).reindex(columns=["id", "onset_median_lat", "onset_median_lon", "onset_median_spread_km", "onset_median_n_methods"])
    return d.dropna(subset=["onset_median_lat"])


def event_loc(ids):
    out = os.path.join(P.W, "event_loc.parquet")
    if os.path.exists(out):
        return pd.read_parquet(out)
    fs = [f for f in glob.glob("/data/wsd01/ak287/locate_v3/days/*/locations.csv") if os.path.getsize(f) > 50]
    with Pool(16) as p:
        L = pd.concat(p.map(_day, fs, chunksize=50), ignore_index=True)
    L = L[L.id.isin(ids)].drop_duplicates("id")
    import locators as LC
    L["src_elev_km"] = LC.L.elevation(L.onset_median_lat.to_numpy(), L.onset_median_lon.to_numpy()) / 1000
    L = L.rename(columns={"onset_median_spread_km": "loc_spread_km", "onset_median_n_methods": "n_methods"})[["id", "src_elev_km", "loc_spread_km", "n_methods"]]
    L.to_parquet(out, index=False)
    return L


def heldout(D, G, rcol):
    D = D.assign(R=D[rcol])
    mt = P.fit_censored(D[D.half == 0], G)
    te = D[D.half == 1]; te = te[te.groupby("id").cens.transform("sum") == 0]; te = te[te.groupby("id").station.transform("size") >= 4]
    c = te.la - te.station.map(G).fillna(0) + mt["N"] * np.log10(te.R) + mt["K"] * te.R
    return te.assign(r=c - c.groupby(te.id).transform("mean")), mt


def main():
    A = P.load()
    A = A[(A.label == "su") & (A.loc_basis == "catalog")].copy()
    L = event_loc(set(A.id))
    st = pd.read_csv(os.path.join(P.REPO, "data", "trends", "stations.csv")); st["station"] = st.net + "." + st.sta
    A = A.merge(L, on="id").merge(st[["station", "elev_m"]], on="station")
    A["epi"] = A.R
    A["dz"] = A.src_elev_km - A.elev_m / 1000
    A["R3"] = np.maximum(np.hypot(A.epi, A.dz), P.R_MIN)
    A["cens"] = A.snr_db < P.SNR_MIN
    A = A[A.groupby(["id", "band"]).cens.transform(lambda c: (~c).sum()) >= 2]
    idx = {e: i for i, e in enumerate(sorted(A.id.unique()))}; A["half"] = A.id.map(idx) % 2
    G = json.load(open(os.path.join(P.W, "eq_site.json")))["site"]
    print("source height km (median, 10-90%):", round(A.src_elev_km.median(), 2), A.src_elev_km.quantile([.1, .9]).round(2).tolist(),
          "| height difference to station km:", round(A.dz.median(), 2), "| location spread km median:", round(L.loc_spread_km.median(), 2), flush=True)
    out = dict(src_elev_med=float(A.src_elev_km.median()), dz_med=float(A.dz.median()), spread_med=float(L.loc_spread_km.median()), bands={})
    for b in ["1-2", "2-4", "4-8", "8-16"]:
        D = A[(A.band == b) & A.station.isin(G[b].keys())]; Gb = pd.Series(G[b]); res = {}
        for rcol in ["epi", "R3"]:
            te, mt = heldout(D, Gb, rcol)
            bins = P.binned(te[rcol].to_numpy(), te.r.to_numpy(), EDGES)
            res[rcol] = dict(K=round(mt["K"], 4), std=round(float(te.r.std()), 3), bins=bins,
                             worst=round(float(max(abs(x["med"]) for x in bins)), 3))
            if rcol == "R3":
                near = te[te.R3 <= 4]
                q = near.loc_spread_km.quantile([1 / 3, 2 / 3]).to_numpy()
                grp = pd.cut(near.loc_spread_km, [-1, q[0], q[1], 99], labels=["small", "medium", "large"])
                res["near_by_spread"] = {str(k): dict(med=round(float(v.median()), 3), n=int(v.size)) for k, v in near.r.groupby(grp, observed=True)}
                res["spread_cuts_km"] = [round(float(x), 2) for x in q]
        out["bands"][b] = res
        print(b, "| epicentral: spread", res["epi"]["std"], "worst bin", res["epi"]["worst"], [(round(x["r"], 1), x["med"]) for x in res["epi"]["bins"]], flush=True)
        print("     | 3-D:        spread", res["R3"]["std"], "worst bin", res["R3"]["worst"], [(round(x["r"], 1), x["med"]) for x in res["R3"]["bins"]], flush=True)
        print("     | near (R3<=4 km) by location spread", res["near_by_spread"], "cuts", res["spread_cuts_km"], flush=True)
    json.dump(out, open(os.path.join(P.W, "near_check.json"), "w"), indent=1)
    print("NEAR_DONE")


if __name__ == "__main__":
    main()
