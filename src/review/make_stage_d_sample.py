#!/usr/bin/env python
"""
Build a stratified random sample of su events for a Stage-D validation run.

Reproduces the stage_d_sample100.csv recipe (~N/16 events per year 2010-2025,
fixed seed, NO filtering on num_stations so the success rate is not inflated by
cherry-picking well-recorded events) and, with --superset-of, guarantees the
new sample CONTAINS an older one. That matters because the 100-event run's
solutions are already in amp_rainier.db under amp_method_id=100: keeping the
same 100 events in the 400 lets the six-band and four-band configs be compared
on identical events, not just on identical statistics.

    python review/make_stage_d_sample.py -n 400 \
        --superset-of review/stage_d_sample100.csv \
        --out review/stage_d_sample400.csv
"""
import argparse

import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--catalog", default="../data/catalog_output/enveloc_located_all.csv")
ap.add_argument("-n", type=int, default=400)
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--superset-of", default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()

cat = pd.read_csv(a.catalog)
su = cat[cat["most_common_class"] == "su"].copy()
print(f"catalog rows {len(cat)} -> su {len(su)}")

forced = pd.DataFrame()
if a.superset_of:
    prev = pd.read_csv(a.superset_of)
    forced = su[su["event_id"].isin(prev["event_id"])]
    print(f"forced in from {a.superset_of}: {len(forced)} of {len(prev)}")

pool = su[~su["event_id"].isin(forced.get("event_id", []))]
need = a.n - len(forced)
years = sorted(su["year"].unique())
per = max(1, need // len(years))
print(f"years {years[0]}-{years[-1]} ({len(years)}), drawing ~{per}/year for {need} more")

picks = []
for y in years:
    g = pool[pool["year"] == y]
    picks.append(g.sample(min(per, len(g)), random_state=a.seed))
extra = pd.concat(picks) if picks else pd.DataFrame()

# Top up from whatever is left if per-year pools ran short of `need`.
short = need - len(extra)
if short > 0:
    rest = pool[~pool["event_id"].isin(extra["event_id"])]
    if len(rest):
        extra = pd.concat([extra, rest.sample(min(short, len(rest)), random_state=a.seed)])

out = pd.concat([forced, extra]).drop_duplicates("event_id").sort_values("rounded_start")
out.to_csv(a.out, index=False)
print(f"\nwrote {a.out}: {len(out)} events")
print(out.groupby("year").size().to_string())
