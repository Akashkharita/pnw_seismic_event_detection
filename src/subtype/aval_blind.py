"""Blind labelling round for the storm-avalanche score (C145), 11 Dec 2026.

40 winter (Nov-Apr) sample su from 2020-2025 (infrasound era), M < 3, none of them on the Avalanche Review page:
  high   12 with P(aval) > 0.5
  mid    10 with 0.2 <= P <= 0.5
  heard   8 heard on infrasound (direct rule fired), any P   (rock / ice fall candidates)
  low    10 with P < 0.05 and M >= -0.2 (fresh or light snow)
Random within each group, shuffled, shown under page codes B01..B40; the key (code -> id, group, P, ex, snow) stays in
O/key.csv and is not published. Fetch as long_su.py / aval_review.py (network, 3-component, infrasound).
  ~/miniconda3/envs/surface/bin/python src/subtype/aval_blind.py events|fetch|score
Out: /data/wsd01/ak287/subtype/infra_scan/aval_blind/{events.csv, key.csv, wave/, infra/, result.txt}
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import aval_review as AR                                       # noqa: E402

O = "/data/wsd01/ak287/subtype/infra_scan/aval_blind"
N = dict(high=12, mid=10, heard=8, low=10)


def events():
    rng = np.random.default_rng(23)
    P = pd.read_parquet("/data/wsd01/ak287/subtype/aval_score/events.parquet")
    D = pd.read_parquet("/data/wsd01/ak287/source/epoch/physics_catalog/dur_map.parquet")[["id", "lat", "lon", "sector", "n_sta", "snr_db", "p_F"]]
    P = P.merge(D, on="id"); seen = set(pd.read_csv(os.path.join(AR.O, "events.csv")).id)
    P = P[(pd.to_datetime(P.t, utc=True).dt.year >= 2020) & (P.M < 3) & P.g.isin(["fresh", "light", "none"]) & ~P.id.isin(seen)]
    pools = dict(high=P[P.p_aval > 0.5], mid=P[(P.p_aval >= 0.2) & (P.p_aval <= 0.5)], heard=P[P.fire == 1],
                 low=P[(P.p_aval < 0.05) & P.g.isin(["fresh", "light"]) & (P.M >= -0.2)])
    S, used = [], set()
    for g, n in N.items():
        z = pools[g][~pools[g].id.isin(used)]; print(g, "pool", len(z))
        z = z.iloc[rng.choice(len(z), min(n, len(z)), replace=False)].assign(grp=g); used |= set(z.id); S.append(z)
    E = pd.concat(S).sample(frac=1, random_state=4).reset_index(drop=True)
    E["code"] = [f"B{i + 1:02d}" for i in range(len(E))]
    os.makedirs(O, exist_ok=True)
    E[["code", "id", "grp", "p_aval", "ex", "g", "snow72", "M", "fire", "surf_elev_km", "d_summit_km"]].to_csv(os.path.join(O, "key.csv"), index=False)
    E.assign(kind="aval_blind", cls="su", t0=pd.to_datetime(E.t, utc=True), dur=E.dur_e_bb_r)[
        ["id", "code", "kind", "cls", "lat", "lon", "t0", "dur", "M", "sector", "n_sta", "snr_db"]].to_csv(os.path.join(O, "events.csv"), index=False)
    print(E.grp.value_counts().to_dict())


def fetch():
    AR.O = O
    AR.fetch()


if __name__ == "__main__":
    {"events": events, "fetch": fetch}[sys.argv[1]]()
