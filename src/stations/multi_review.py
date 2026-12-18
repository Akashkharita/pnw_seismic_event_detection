"""Review set for the user (12 Dec 2026): are the "multi" windows of coherence.py two events, or one event in surges?
Half of the P(aval) > 0.5 events carry the flag (3% at P < 0.05), so the answer decides what the flag means for the catalog.
Groups (hidden on the page, kept in O/key.csv):
  gallery      12  the 12 high-P multi events of the first gallery (scratchpad high_p_multi.png, panel numbers in 'panel')
  high_multi   12  more P(aval) > 0.5 with the multi flag
  low_multi     8  P(aval) < 0.2 with the multi flag (control: multi without a long tail)
  high_single   8  P(aval) > 0.5 without it (control: long tail, one transient)
Shuffled, codes M01..M40.
  ~/miniconda3/envs/surface/bin/python src/stations/multi_review.py events|fetch
Out: /data/wsd01/ak287/coherence/multi_review/{events.csv, key.csv, wave/, infra/}
"""
import os, sys, glob
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))

O = "/data/wsd01/ak287/coherence/multi_review"
GAL = ["v2_254368", "v2_27904", "v2_191716", "v2_16187", "v2_491148", "v2_374277", "v2_142998", "v2_225200", "v2_115556",
       "v2_121080", "v2_49253", "v2_16042"]
N = dict(high_multi=12, low_multi=8, high_single=8)


def events():
    E = pd.concat([pd.read_parquet(f) for f in glob.glob("/data/wsd01/ak287/coherence/env_events/[12]*.parquet")])
    P = pd.read_parquet("/data/wsd01/ak287/subtype/aval_score/events.parquet")
    D = pd.read_parquet("/data/wsd01/ak287/source/epoch/physics_catalog/dur_map.parquet")[["id", "lat", "lon", "sector", "n_sta", "snr_db"]]
    P = P.merge(D, on="id").merge(E[["id", "multi", "multi_dt", "multi_n"]], on="id")
    S = [P[P.id.isin(GAL)].assign(grp="gallery", panel=lambda d: d.id.map({k: i + 1 for i, k in enumerate(GAL)}))]
    rest = P[~P.id.isin(GAL)]
    pools = dict(high_multi=rest[(rest.p_aval > 0.5) & rest.multi], low_multi=rest[(rest.p_aval < 0.2) & rest.multi],
                 high_single=rest[(rest.p_aval > 0.5) & ~rest.multi])
    for g, n in N.items():
        print(g, "pool", len(pools[g])); S.append(pools[g].sample(n, random_state=5).assign(grp=g))
    X = pd.concat(S).sample(frac=1, random_state=11).reset_index(drop=True)
    X["code"] = [f"M{i + 1:02d}" for i in range(len(X))]
    os.makedirs(O, exist_ok=True)
    X[["code", "id", "grp", "panel", "p_aval", "ex", "g", "multi", "multi_dt", "multi_n", "M"]].to_csv(f"{O}/key.csv", index=False)
    X.assign(kind="multi_review", cls="su", t0=pd.to_datetime(X.t, utc=True), dur=X.dur_e_bb_r)[
        ["id", "code", "kind", "cls", "lat", "lon", "t0", "dur", "M", "sector", "n_sta", "snr_db"]].to_csv(f"{O}/events.csv", index=False)
    print(X.grp.value_counts().to_dict(), len(X), "events")


def fetch():
    import aval_review as AR
    AR.O = O
    AR.fetch()


if __name__ == "__main__":
    {"events": events, "fetch": fetch}[sys.argv[1]]()
