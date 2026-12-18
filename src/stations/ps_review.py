"""Review set for the user (13 Dec 2026): are the su that coherence.py calls quake-like (S prob >= 0.7 at RCS/STAR/RCM) real
quakes with P and S, or noise S picks? The flag fires on 28% of catalog su but 8% of PNSN-matched su (C147).
Groups (hidden on the page, kept in O/key.csv):
  flagged    20  tier A su with a location and qc_quake_like; 10 from 2010-19, 10 from 2020+ (RCM 3-component)
  clean_su    4  tier A su with s_near_max < 0.4 (control: no S)
  eq          4  tier A eq with qc_quake_like within 15 km of the summit (control: real quakes)
Shuffled, codes Q01..Q28.
  ~/miniconda3/envs/surface/bin/python src/stations/ps_review.py events|fetch
Out: /data/wsd01/ak287/coherence/ps_review/{events.csv, key.csv, wave/, infra/}
"""
import os, sys
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))

O = "/data/wsd01/ak287/coherence/ps_review"
SUM = (46.8529, -121.7604)


def events():
    d = pd.read_parquet("/data/wsd01/ak287/coherence/coherence.parquet")
    d = d.merge(pd.read_csv("/data/wsd01/ak287/catalog_v3/catalog_v3.csv", usecols=["event_id", "lat", "lon"]), on="event_id")
    d = d[(d.tier == "A") & d.lat.notna() & d.s_near_max.notna()]
    d["yr"] = pd.to_datetime(d.onset_utc).dt.year
    d["d_sum"] = np.hypot((d.lat - SUM[0]) * 111.2, (d.lon - SUM[1]) * 111.2 * np.cos(np.radians(SUM[0])))
    su, f = d[d.label == "su"], d.qc_quake_like.astype(bool)
    pools = [("flagged", su[f[su.index] & (su.yr < 2020)], 10), ("flagged", su[f[su.index] & (su.yr >= 2020)], 10),
             ("clean_su", su[su.s_near_max < 0.4], 4), ("eq", d[(d.label == "eq") & f & (d.d_sum < 15)], 4)]
    S = []
    for g, p, n in pools:
        print(g, "pool", len(p)); S.append(p.sample(n, random_state=7).assign(grp=g))
    X = pd.concat(S).sample(frac=1, random_state=13).reset_index(drop=True)
    X["code"] = [f"Q{i + 1:02d}" for i in range(len(X))]
    os.makedirs(O, exist_ok=True)
    X[["code", "id", "grp", "label", "tier", "M", "yr", "d_sum", "s_near_max", "s_near_sta", "n_near_3c", "qc_multi", "qc_bad_sta"]].to_csv(
        f"{O}/key.csv", index=False)
    X.assign(kind="ps_review", cls="su", t0=pd.to_datetime(X.onset_utc, utc=True), dur=np.nan, sector="", snr_db=np.nan)[
        ["id", "code", "kind", "cls", "lat", "lon", "t0", "dur", "M", "sector", "n_sta", "snr_db"]].to_csv(f"{O}/events.csv", index=False)
    print(X.grp.value_counts().to_dict(), len(X), "events")


def fetch():
    import aval_review as AR
    AR.O = O
    AR.fetch()


if __name__ == "__main__":
    {"events": events, "fetch": fetch}[sys.argv[1]]()
