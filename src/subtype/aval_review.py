"""Events for the Avalanche Review page: catalog su with a high storm-avalanche probability (C145) next to low-P controls (11 Dec 2026).

2020+ only (infrasound). High: a random 24 of the sample su with P(aval) > 0.5 (fresh or light snow, M < 3); control: for each
of the first 12 high picks, a random su of the same snow stratum with P(aval) < 0.05 and M within 0.25. Random, not top-P,
so the page gives an honest look at what P > 0.5 means. Fetch exactly like long_su.py (network + 3-component + infrasound).
  ~/miniconda3/envs/surface/bin/python src/subtype/aval_review.py events|fetch
Out: /data/wsd01/ak287/subtype/infra_scan/aval_review/{events.csv, wave/, infra/}
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "source"))
import loud_infra as LI                                        # noqa: E402

O = "/data/wsd01/ak287/subtype/infra_scan/aval_review"
N_HIGH, N_CTRL = 24, 12


def events():
    rng = np.random.default_rng(5)
    P = pd.read_parquet("/data/wsd01/ak287/subtype/aval_score/events.parquet")
    D = pd.read_parquet("/data/wsd01/ak287/source/epoch/physics_catalog/dur_map.parquet")[["id", "lat", "lon", "sector", "n_sta", "snr_db", "p_F"]]
    P = P.merge(D, on="id"); P = P[(pd.to_datetime(P.t, utc=True).dt.year >= 2020) & (P.M < 3)]
    H = P[P.p_aval > 0.5]; H = H.iloc[rng.choice(len(H), N_HIGH, replace=False)].assign(grp="high")
    C, used = [], set()
    for r in H.head(N_CTRL).itertuples():
        z = P[(P.g == r.g) & (P.p_aval < 0.05) & ((P.M - r.M).abs() < 0.25) & ~P.id.isin(used)]
        if len(z):
            c = z.iloc[rng.integers(len(z))]; C.append(c); used.add(c.id)
    E = pd.concat([H, pd.DataFrame(C).assign(grp="low")])
    os.makedirs(O, exist_ok=True)
    E.assign(kind="aval_review", cls="su", t0=pd.to_datetime(E.t, utc=True), dur=E.dur_e_bb_r)[
        ["id", "kind", "cls", "grp", "lat", "lon", "t0", "dur", "M", "ex", "p_aval", "g", "snow72", "surf_elev_km", "d_summit_km",
         "sector", "n_sta", "snr_db", "p_F", "fire"]].to_csv(os.path.join(O, "events.csv"), index=False)
    print(E.groupby("grp").size().to_dict(), "events")


def fetch():
    LI.O = O
    LI.fetch()
    E = pd.read_csv(os.path.join(O, "events.csv")); os.makedirs(os.path.join(O, "infra"), exist_ok=True); n = 0
    for r in E.itertuples():
        p = os.path.join(O, "wave", f"{r.id}.npz")
        if not os.path.exists(p):
            continue
        sites = np.load(p, allow_pickle=True)["sites"].item()
        if not sites:
            continue
        k = sorted(sites, key=lambda q: sites[q]["d"])
        np.savez_compressed(os.path.join(O, "infra", f"{r.id}.npz"), data=np.array([sites[q]["x"][0] for q in k], dtype=object),
                            stations=np.array(["CC." + q for q in k]), fs=np.array([sites[q]["fs"] for q in k]),
                            dist=np.array([sites[q]["d"] for q in k]), start=str(pd.Timestamp(r.t0) - pd.Timedelta(seconds=LI.PRE)),
                            allow_pickle=True)
        n += 1
    print(n, "events with infrasound", "AVAL_FETCH_DONE", flush=True)


if __name__ == "__main__":
    {"events": events, "fetch": fetch}[sys.argv[1]]()
