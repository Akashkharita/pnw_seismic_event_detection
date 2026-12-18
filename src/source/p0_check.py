"""Is the 'P probability ~ 0' group of good-SNR su real or an artifact? (8 Dec 2026)

make_su3d.py found ~14% of su (3-comp SNR >= 35 dB) with PhaseNet P probability < 0.1 at the onset, where the reference
snow avalanches sit. Before calling them 'emergent' su, test the artifact routes:
  instrument / station   per-station P (pn3c.one rerun, stations kept): P<0.1 share by station, sampling rate, band (HH/BH/EH)
  agreement              events with >= 2 stations: do the other stations also give a low P? (event property vs one station)
  onset placement        onset time from the catalog time (an onset far from t0 can be a different event)
  SNR                    share by 3-comp SNR bin
  time                   share by year and by month (season vs network change)
  weights                stead weight on the same events (rank agreement)
Physics (only if the artifact routes look clean): rise, duration, M, elevation, distance from summit (well located),
infrasound heard, snow/wind/storm, for P0 (< 0.1) vs hump (>= 0.3) su.
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/p0_check.py
Out: W/audit/su3d/{pn3c_stations.parquet, p0_check.json}
"""
import os, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
import pn3c
warnings.filterwarnings("ignore")
W = pn3c.W; O = f"{W}/audit/su3d"; I3 = pn3c.I3


def meta(eid):
    sites = np.load(f"{I3}/{eid}.npz", allow_pickle=True)["sites"][0]
    return [dict(id=eid, sta=k, fs=float(v["fs"]), band=v["cha"][0][:2]) for k, v in sites.items()]


def share(d, by, col="p0"):
    g = d.groupby(by, observed=True)[col].agg(["mean", "size"]); g["mean"] = g["mean"].round(3)
    return {str(k): [float(r["mean"]), int(r["size"])] for k, r in g.iterrows()}


def main():
    ids = open(f"{O}/ids.txt").read().split(); ids = [i for i in ids if os.path.exists(f"{I3}/{i}.npz")]
    p = f"{O}/pn3c_stations.parquet"
    if not os.path.exists(p):
        with Pool(16) as pool:
            S = pd.DataFrame([x for y in pool.map(pn3c.one, ids, chunksize=4) for x in y])
            M = pd.DataFrame([x for y in pool.map(meta, ids, chunksize=8) for x in y])
        S.merge(M, on=["id", "sta"], how="left").to_parquet(p, index=False)
    S = pd.read_parquet(p); S["p0"] = (S.p_max_instance < 0.1).astype(int)
    E = pd.read_parquet(f"{O}/pn3c.parquet")[["id", "p_max_instance", "p_max_stead", "snr_db", "t_on"]]
    E = E[E.snr_db >= 35].copy(); E["p0"] = (E.p_max_instance < 0.1).astype(int); E["hump"] = (E.p_max_instance >= 0.3).astype(int)
    V = pd.read_parquet(f"{W}/physics_catalog/events.parquet", columns=["id", "rise_bb_r", "dur_e_bb_r", "M", "snr_db", "month", "year", "fire", "sens"]).rename(columns={"snr_db": "snr_cat"})
    C = pd.read_parquet(f"{W}/catalog_columns.parquet", columns=["id", "loc_ok", "loc_spread_km", "surf_elev_km", "d_summit_km", "snow72", "wind24", "storm_now"])
    E = E.merge(V, on="id", how="left").merge(C, on="id", how="left")
    Ss = S[S.snr_db >= 35]
    res = dict(n_events=int(len(E)), p0_share=round(float(E.p0.mean()), 3), n_station_rows_snr35=int(len(Ss)), station_p0_share=round(float(Ss.p0.mean()), 3))
    # instrument / station
    st = Ss.groupby("sta").p0.agg(["mean", "size"]); st = st[st["size"] >= 30].sort_values("mean")
    res["by_station"] = {k: [round(float(r["mean"]), 3), int(r["size"])] for k, r in st.iterrows()}
    res["by_fs"] = share(Ss, "fs"); res["by_band"] = share(Ss, "band")
    # agreement between stations of one event (each station vs the median of the others)
    multi = S[S.snr_db >= 25].groupby("id").filter(lambda d: len(d) >= 2)
    agree = []
    for eid, d in multi.groupby("id"):
        for i in range(len(d)):
            agree.append((d.p_max_instance.iloc[i], np.median(np.delete(d.p_max_instance.values, i))))
    a = np.array(agree); low = a[:, 0] < 0.1
    res["agreement"] = dict(n_pairs=int(len(a)), rank_corr=round(float(pd.Series(a[:, 0]).corr(pd.Series(a[:, 1]), method="spearman")), 3),
                            others_low_when_this_low=round(float((a[low, 1] < 0.1).mean()), 3), others_low_when_this_high=round(float((a[a[:, 0] >= 0.3, 1] < 0.1).mean()), 3),
                            others_median_when_this_low=round(float(np.median(a[low, 1])), 3))
    # onset placement, SNR, time
    E["t_on_bin"] = pd.cut(E.t_on, [-60, -5, 5, 15, 40, 240]); res["by_t_on"] = share(E, "t_on_bin")
    E["snr_bin"] = pd.cut(E.snr_db, [35, 40, 45, 50, 80]); res["by_snr3c"] = share(E, "snr_bin")
    res["by_year"] = share(E, "year"); res["by_month"] = share(E, "month")
    E["winter"] = E.month.isin([11, 12, 1, 2, 3, 4]); res["by_winter"] = share(E, "winter")
    # stead weight
    res["stead"] = dict(spearman=round(float(E.p_max_instance.corr(E.p_max_stead, method="spearman")), 3),
                        stead_median_p0=round(float(E[E.p0 == 1].p_max_stead.median()), 3), stead_median_hump=round(float(E[E.hump == 1].p_max_stead.median()), 3),
                        p0_in_lowest_stead_quintile=round(float((E[E.p0 == 1].p_max_stead <= E.p_max_stead.quantile(0.2)).mean()), 3))
    # physics: P0 vs hump
    G = E[E.p0.astype(bool) | E.hump.astype(bool)].copy(); G["grp"] = np.where(G.p0 == 1, "P0", "hump")
    G["good_loc"] = G.loc_ok.fillna(False).astype(bool) & (G.loc_spread_km.fillna(9) < 1.5)
    G["heard"] = np.where(G.sens >= 0.5, G.fire, np.nan)
    phys = {}
    for c in ["rise_bb_r", "dur_e_bb_r", "M", "snr_cat", "snr_db", "snow72", "wind24"]:
        phys[c] = G.groupby("grp")[c].median().round(2).to_dict()
    phys["storm_now"] = G.groupby("grp").storm_now.mean().round(3).to_dict()
    phys["heard_share"] = G.groupby("grp").heard.mean().round(3).to_dict(); phys["heard_n"] = G.groupby("grp").heard.count().to_dict()
    gl = G[G.good_loc]
    phys["elev_km_goodloc"] = gl.groupby("grp").surf_elev_km.median().round(2).to_dict(); phys["d_summit_km_goodloc"] = gl.groupby("grp").d_summit_km.median().round(2).to_dict()
    phys["n_goodloc"] = gl.grp.value_counts().to_dict(); phys["n"] = G.grp.value_counts().to_dict()
    res["physics_p0_vs_hump"] = phys
    E[["id", "p_max_instance", "p_max_stead", "snr_db", "t_on", "p0", "hump"]].to_csv(f"{O}/p0_events.csv", index=False)
    for k, v in res.items():
        print(k, json.dumps(v, default=str), flush=True)
    json.dump(res, open(f"{O}/p0_check.json", "w"), indent=1, default=str); print("P0_DONE", flush=True)


if __name__ == "__main__":
    main()
