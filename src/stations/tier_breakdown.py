"""Where do the published catalog's events of one month go under the new rules (17-station network, one event per 12 s
onset, duplicates merged)?  Tiers (proposal, 23 Nov 2026):
  A  trend-safe: an event on the 8-station core network (2010-2025) with >= A_MIN core stations
  B  full:       an event on the 17-station network with >= 5 core stations
  C  flagged:    an event on the 17-station network with 3-4 core stations
  -  none:       no new event within MATCH_S of the old onset
Old events: /data/wsd01/ak287/final/catalog.parquet (label, M, n_det); old time = t_catalog - T_OFF (t_onset is on a
10 s grid and scattered; t_catalog - new onset has median 24.8 s, the relabel T_OFF). New events: <run>/{s17,c8}/catalog_split.
  ~/miniconda3/envs/surface/bin/python src/stations/tier_breakdown.py /data/wsd01/ak287/tiers_2024_10 2024-10
"""
import sys
import numpy as np, pandas as pd

RUN, MONTH = sys.argv[1], sys.argv[2]
MATCH_S, A_MIN, T_OFF = 20.0, 5, 25
c = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "t_catalog", "label", "M", "n_det"])
c = c[c.t_catalog.dt.strftime("%Y-%m") == MONTH].copy()
t = c.t_catalog.astype("int64").to_numpy() / 1e9 - T_OFF


def best(net):
    s = pd.read_csv(f"{RUN}/{net}/catalog_split/events.csv").sort_values("onset")
    on, n = s.onset.to_numpy(), s.n_sta.to_numpy()
    out = np.zeros(len(t), int)
    lo, hi = np.searchsorted(on, t - MATCH_S), np.searchsorted(on, t + MATCH_S, side="right")
    for i in range(len(t)):
        if hi[i] > lo[i]:
            out[i] = n[lo[i]:hi[i]].max()
    return out, s


c["n17"], s17 = best("s17")
c["n8"], s8 = best("c8")
c["tier"] = np.select([c.n8 >= A_MIN, c.n17 >= 5, c.n17 >= 3], ["A", "B", "C"], "-")
c["tierB+"] = np.where(c.n17 >= 5, "B+ (>=5 of 17)", np.where(c.n17 >= 3, "C (3-4 of 17)", "none"))
print(f"{MONTH}: old catalog {len(c)} events {c.label.value_counts().to_dict()}")
print(f"new: s17 {len(s17)} sub-events ({(s17.n_sta >= 5).sum()} with >= 5), c8 {len(s8)} ({(s8.n_sta >= A_MIN).sum()} with >= {A_MIN}, {(s8.n_sta >= 4).sum()} with >= 4)")
print("\nold events by tier (A takes precedence over B):")
print(pd.crosstab(c.label, c.tier, margins=True).to_string())
print("\nshare of each old label kept at >= 5 of 17 stations:", (c.n17 >= 5).groupby(c.label).mean().round(3).to_dict())
mb = pd.cut(c.M, [-9, 0, 0.5, 1, 1.5, 9], labels=["<0", "0-0.5", "0.5-1", "1-1.5", ">=1.5"])
print("\nby magnitude (share with >= 5 of 17 / share in tier A):")
print(pd.DataFrame({"n": c.groupby(mb, observed=False).size(), ">=5 of 17": (c.n17 >= 5).groupby(mb, observed=False).mean().round(3),
                    "A": (c.tier == "A").groupby(mb, observed=False).mean().round(3)}).to_string())
print("\nby old detecting-station count (n_det):")
nb = pd.cut(c.n_det, [2, 3, 4, 6, 9, 14, 99])
print(pd.DataFrame({"n": c.groupby(nb, observed=False).size(), ">=5 of 17": (c.n17 >= 5).groupby(nb, observed=False).mean().round(3)}).to_string())
new5 = s17[s17.n_sta >= 5].onset.to_numpy()
miss = sum(not np.any(np.abs(t - x) <= MATCH_S) for x in new5)
print(f"\nnew >=5-station events with no old event within {MATCH_S:.0f} s: {miss} of {len(new5)}")
c.to_csv(f"{RUN}/tiers.csv", index=False)
