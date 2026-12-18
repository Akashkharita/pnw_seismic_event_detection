"""Where does the catalog lose the 2022-25 su that the raw detector still sees? The RCS + LO2 raw detection pairs
(pair_raw.py cache, LO2 snr >= SNR) followed through each stage of the catalog count (pair_trend / drift_review.events):
  1 assoc:   a catalog_v2 event holds this LO2 detection as its LO2 member (associate_catalog: >= 3 stations, one vote
             per station, merges),
  2 rcs:     that event also has an RCS member,
  3 v13:     both v13 rows exist (relabel qxn.csv, pair_trend cache),
  4 size:    la_LO2 >= the completeness cut,
  5 su:      the v13 pair label (sum_prob over the RCS and LO2 rows) is su.
Per era, the share of raw pairs (detector both-su / either-su / all) that survives each stage. The stage whose
survival drops in 2022-25 is where the step is made.

  ~/miniconda3/envs/surface/bin/python src/trends/pair_trace.py
Out: data/trends/pair_trace.txt / .json; /data/wsd01/ak287/trends/pair_trace.parquet (traced pairs); /data/wsd01/ak287/trends/members_rcs_lo2.parquet (cache)
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import TR
from old_labels import sum_prob
from pair_trend import CACHE as QCACHE
from pair_raw import CACHE as RAW

MEM = "/data/wsd01/ak287/trends/members_rcs_lo2.parquet"
SNR = 5
ERA = {"2018-21": (2018, 2021), "2022-25": (2022, 2025)}


def members():
    if os.path.exists(MEM):
        return pd.read_parquet(MEM)
    parts = []
    for c in pd.read_csv(os.path.join(TR, "..", "catalog_v2", "members.csv.gz"), usecols=["event_id", "sta", "tp", "cls"], chunksize=2_000_000):
        parts.append(c[c.sta.isin(["UW.LO2", "UW.RCS"])])
    M = pd.concat(parts, ignore_index=True)
    M.to_parquet(MEM, index=False)
    return M


def main():
    P = pd.read_parquet(RAW)
    P = P[P.snr_lo2 >= SNR].copy()
    P["year"] = pd.to_datetime(P.day).dt.year
    P = P[P.year >= 2018]
    P["era"] = np.where(P.year <= 2021, "2018-21", "2022-25")
    P["key"] = (P.t * 10).round().astype("int64")
    M = members()
    lo2 = M[M.sta == "UW.LO2"].assign(key=lambda x: (x.tp * 10).round().astype("int64")).drop_duplicates("key")
    P = P.merge(lo2[["key", "event_id"]], on="key", how="left")
    rcs_ev = set(M.event_id[M.sta == "UW.RCS"])
    P["id"] = "v2_" + P.event_id.astype("Int64").astype(str)
    Q = pd.read_parquet(QCACHE)
    both = Q.groupby("id").station.nunique()
    two = set(both.index[both == 2])
    L = sum_prob(Q[Q.id.isin(two) & Q.id.isin(set(P.id))])
    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet", columns=["id", "station", "amp"])
    A = A[(A.station.astype(str) == "UW.LO2") & A.id.isin(set(P.id))]
    la = pd.Series(np.log10(A.amp.astype(float).to_numpy()), index=A.id.to_numpy())
    la = la[~la.index.duplicated()]
    cut = json.load(open(os.path.join(TR, "pair_trend.json")))["lo2_cuts"]["complete"]
    P["s1"] = P.event_id.notna()
    P["s2"] = P.s1 & P.event_id.isin(rcs_ev)
    P["s3"] = P.s2 & P.id.isin(two)
    P["s4"] = P.s3 & (P.id.map(la) >= cut)
    P["s5"] = P.s4 & (P.id.map(L.label) == "su")
    P["v13"] = P.id.map(L.label)
    T = [f"raw RCS+LO2 pairs, LO2 snr >= {SNR}, 2018-25: {len(P)}; la cut {cut}",
         "share surviving each stage (cumulative): 1 in a catalog event (LO2 member) | 2 event has RCS | 3 both v13 rows | 4 la >= cut | 5 v13 su"]
    out = {}
    for kind, m in [("both_su", (P.c_lo2 == "su") & (P.c_rcs == "su")), ("either_su", (P.c_lo2 == "su") | (P.c_rcs == "su")),
                    ("not_su", (P.c_lo2 != "su") & (P.c_rcs != "su")), ("all", P.c_lo2.notna())]:
        T.append(f"\n{kind}:")
        for e, g in P[m].groupby("era"):
            s = [round(float(g[f"s{i}"].mean()), 3) for i in range(1, 6)]
            v = g[g.s4].v13.value_counts(normalize=True).round(3).to_dict()
            out[f"{kind} {e}"] = dict(n=len(g), survive=s, v13_at_stage4=v)
            T.append(f"  {e}: n={len(g):5d}  " + "  ".join(f"{i + 1}:{x:.3f}" for i, x in enumerate(s)) + f"   v13 labels after stage 4: {v}")
    T.append("\nyearly, detector either-su: stage 1 | 2 | 4 | 5 survival")
    for y, g in P[(P.c_lo2 == "su") | (P.c_rcs == "su")].groupby("year"):
        T.append(f"  {y}: n={len(g):4d}  " + "  ".join(f"{g[c].mean():.2f}" for c in ["s1", "s2", "s4", "s5"]))
    P.drop(columns=["key"]).to_parquet("/data/wsd01/ak287/trends/pair_trace.parquet", index=False)
    P.drop(columns=["key"]).to_csv("/data/wsd01/ak287/trends/pair_trace.csv", index=False)
    open(os.path.join(TR, "pair_trace.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "pair_trace.json"), "w"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    main()
