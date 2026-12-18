"""Catalog v3 tiers per event and per year, from the split catalog of the 17-station run (catalog_v3/run.sh).
  n_core8 = core stations (2010-2025 network) among the stations sharing the event's onset (within 12 s)
  tier A: n_core8 >= 5 (trend-safe)   B: >= 5 of 17, not A   C: 3-4 of 17
Note: the October 2024 breakdown (tier_breakdown.py) took A from a separate core-8-only run; here A is counted inside
the 17-station event, so the two can differ slightly (checked by --check against tiers_2024_10).
  ~/miniconda3/envs/surface/bin/python src/stations/v3_tiers.py /data/wsd01/ak287/catalog_v3 [--check]
"""
import os, sys
import numpy as np, pandas as pd

CORE8 = {"UW.STAR", "UW.RCM", "UW.RCS", "CC.OBSR", "UW.RER", "CC.PANH", "UW.LON", "UW.FMW"}
D = sys.argv[1]
E = pd.read_csv(f"{D}/catalog_split/events.csv")
E["n_core8"] = E.stations.str.split(",").map(lambda s: len(CORE8.intersection(s)))
E["tier"] = np.select([E.n_core8 >= 5, E.n_sta >= 5, E.n_sta >= 3], ["A", "B", "C"], "-")
E["year"] = pd.to_datetime(E.onset, unit="s").dt.year
E.to_csv(f"{D}/events_tiers.csv", index=False)
T = pd.crosstab(E.year, E.tier)
T["A+B"] = T.get("A", 0) + T.get("B", 0)
print(f"{len(E)} events; tiers {E.tier.value_counts().to_dict()}")
print(T.to_string())

# Core health per day: all 8 core stations have a detection file and none is in a station-QC bad span
# (data/station_qc/bad_spans.csv; association and split do not use those spans). Tier A trends: A events per healthy day.
R0 = "/home/ak287/pnw_seismic_event_detection"
days = pd.date_range("2010-01-01", "2025-12-31", freq="D")
ok = pd.DataFrame(True, index=days, columns=sorted(CORE8))
for s in CORE8:
    have = set()
    for y in range(2010, 2026):
        dd = f"{D}/det/{y}"
        have |= {pd.Timestamp(f.split("_")[1]) for f in os.listdir(dd) if f.startswith(s + "_") and f.endswith("_events.csv")} if os.path.isdir(dd) else set()
    ok[s] = ok.index.isin(list(have))
B = pd.read_csv(f"{R0}/data/station_qc/bad_spans.csv")
for r in B[B.station.isin(CORE8)].itertuples():
    ok.loc[(ok.index >= pd.Timestamp(r.start)) & (ok.index < pd.Timestamp(r.end)), r.station] = False
healthy = ok.all(axis=1)
healthy.rename("core8_healthy").to_csv(f"{D}/core8_health.csv", index_label="day")
E["day"] = pd.to_datetime(E.onset, unit="s").dt.normalize()
E["core8_healthy"] = E.day.map(healthy).fillna(False)
E.to_csv(f"{D}/events_tiers.csv", index=False)
H = pd.DataFrame({"healthy_days": healthy.groupby(healthy.index.year).sum(),
                  "A_on_healthy": E[(E.tier == "A") & E.core8_healthy].groupby("year").size()}).fillna(0).astype(int)
H["A_per_healthy_day"] = (H.A_on_healthy / H.healthy_days.where(H.healthy_days > 0)).round(2)
print("\ncore-8 health (all 8 recording, none in a QC bad span) and tier A per healthy day:")
print(H.to_string())
print("\ndays each core station is missing or flagged, per year:")
print((~ok).groupby(ok.index.year).sum().to_string())

if "--check" in sys.argv:
    o = E[(E.onset >= pd.Timestamp("2024-10-01").timestamp()) & (E.onset < pd.Timestamp("2024-11-01").timestamp())]
    c8 = pd.read_csv("/data/wsd01/ak287/tiers_2024_10/c8/catalog_split/events.csv")
    print(f"\nOct 2024: A here {(o.tier == 'A').sum()}, core-8-only run events with >= 5 stations {(c8.n_sta >= 5).sum()}")
