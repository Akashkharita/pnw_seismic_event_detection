"""Blind labelling set for Wes (11 Dec 2026): 100 su from 2020-2025 (infrasound era), M < 3, chosen where his labels
teach us most. Groups (hidden on the page, kept in O/key.csv):
  overlap      20  from the user's 40-event blind set (5 per group) -> labeller agreement
  high         14  P(aval) > 0.5                       (same pools as aval_blind.py)
  mid          12  0.2 <= P <= 0.5
  low          10  P < 0.05, fresh or light snow, M >= -0.2
  heard        14  coherent on >= 8 infrasound arrays (heard_profile/fired.csv)
  long_heard    8  coherent on >= 4 arrays AND long tail (ex > 0.2): rock-ice avalanches?
  long_summer  12  May-Oct, ex > 0.3 (not scored): what runs long without snow?
  long_nosnow  10  winter, no snow in 72 h, ex > 0.3: avalanches without a storm, or long falls?
None of the new 80 were on the Avalanche Review page or in the user's 40. Random within each group, shuffled, codes W001..W100.
  ~/miniconda3/envs/surface/bin/python src/subtype/wes_blind.py events|fetch
Out: /data/wsd01/ak287/subtype/infra_scan/wes_blind/{events.csv, key.csv, wave/, infra/}
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import aval_review as AR                                       # noqa: E402
import aval_blind as AB                                        # noqa: E402

O = "/data/wsd01/ak287/subtype/infra_scan/wes_blind"
N = dict(high=14, mid=12, low=10, heard=14, long_heard=8, long_summer=12, long_nosnow=10)
N_OVERLAP = 5


def events():
    rng = np.random.default_rng(41)
    P = pd.read_parquet("/data/wsd01/ak287/subtype/aval_score/events.parquet")
    D = pd.read_parquet("/data/wsd01/ak287/source/epoch/physics_catalog/dur_map.parquet")[["id", "lat", "lon", "sector", "n_sta", "snr_db", "p_F"]]
    H = pd.read_csv("/data/wsd01/ak287/subtype/infra_scan/heard_profile/fired.csv")[["id", "n_coh"]]
    P = P.merge(D, on="id").merge(H, on="id", how="left"); P["n_coh"] = P.n_coh.fillna(0)
    K = pd.read_csv(os.path.join(AB.O, "key.csv"))
    seen = set(pd.read_csv(os.path.join(AR.O, "events.csv")).id) | set(K.id)
    P = P[(pd.to_datetime(P.t, utc=True).dt.year >= 2020) & (P.M < 3)]
    S = [P[P.id.isin(K.groupby("grp").sample(N_OVERLAP, random_state=2).id)].merge(K[["id", "code"]], on="id")
         .rename(columns={"code": "user_code"}).assign(grp="overlap")]
    P = P[~P.id.isin(seen)]; vis = P.M >= -0.2
    pools = dict(high=P[P.p_aval > 0.5], mid=P[(P.p_aval >= 0.2) & (P.p_aval <= 0.5)],
                 low=P[(P.p_aval < 0.05) & P.g.isin(["fresh", "light"]) & vis], heard=P[P.n_coh >= 8],
                 long_heard=P[(P.n_coh >= 4) & (P.ex > 0.2) & vis], long_summer=P[(P.g == "summer") & (P.ex > 0.3) & vis],
                 long_nosnow=P[(P.g == "none") & (P.ex > 0.3) & vis])
    used = set()
    for g, n in N.items():
        z = pools[g][~pools[g].id.isin(used)]; print(g, "pool", len(z))
        z = z.iloc[rng.choice(len(z), min(n, len(z)), replace=False)].assign(grp=g); used |= set(z.id); S.append(z)
    E = pd.concat(S).sample(frac=1, random_state=9).reset_index(drop=True)
    E["code"] = [f"W{i + 1:03d}" for i in range(len(E))]
    os.makedirs(O, exist_ok=True)
    E[["code", "id", "grp", "user_code", "p_aval", "ex", "g", "snow72", "n_coh", "M", "fire", "surf_elev_km", "d_summit_km"]].to_csv(
        os.path.join(O, "key.csv"), index=False)
    E.assign(kind="wes_blind", cls="su", t0=pd.to_datetime(E.t, utc=True), dur=E.dur_e_bb_r)[
        ["id", "code", "kind", "cls", "lat", "lon", "t0", "dur", "M", "sector", "n_sta", "snr_db"]].to_csv(os.path.join(O, "events.csv"), index=False)
    print(E.grp.value_counts().to_dict(), len(E), "events")


def fetch():
    AR.O = O
    AR.fetch()


if __name__ == "__main__":
    {"events": events, "fetch": fetch}[sys.argv[1]]()
