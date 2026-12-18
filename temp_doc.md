# The QuakeXNet Mt. Rainier Catalog — What It Contains and What Is Located

## Two catalogs, not one

The pipeline produces a **detection catalog** and, downstream of it, a **located catalog**. Only the second one has coordinates.

---

## 1. Detection catalog — `data/master_catalog.csv` / `.parquet` (446 MB / 81 MB)

Output of `build_catalog.py`, aggregating the v3 network-clustered daily CSVs. **1,412,270 events**, 2010-01-01 → 2025-12-31, 5,841 unique days (3 missing: Sep 21–23 2013, empty files).

| class | count | share |
|---|---|---|
| su (surface) | 735,092 | 52.1% |
| eq (earthquake) | 562,634 | 39.8% |
| px (explosion) | 114,544 | 8.1% |

Station counts: min 3, median 4, mean 4.4, max 33. Per-event it carries `mean_auc/mean_max/mean_prob`, `class_votes`, `frac_eq/su/px`, `vote_margin`, `unanimous`, `high_confidence`/`low_confidence`/`ambiguous_class`, `event_id` (`MR…`), and the detecting station list.

**These are not located.** No lat/lon anywhere — the only spatial information is which stations fired. Confidence is modest by design: 19% low-confidence (`mean_max < 0.65`), 24% class-ambiguous (`vote_margin ≤ 0.50`), only 14.8% high-confidence.

One real caveat the QC report flags itself: `mean_auc` is summed, not averaged, in **100%** of rows (1,412,269 / 1,412,270) — use `mean_auc_per_station` instead.

---

## 2. Located catalog — `data/catalog_output/enveloc_located_all.csv` (20 MB)

**128,541 events, all located**, and this is the headline catalog behind the README and the dashboard. Every row has a real ENVELOC solution — zero NaN coordinates, no duplicate `event_id`.

| class | located |
|---|---|
| su | 114,775 |
| px | 13,766 |

Columns: `event_id, rounded_start, date, year, month, hour, most_common_class, num_stations, n_traces_used, enveloc_latitude, enveloc_longitude, dist_from_summit_km, detecting_stations`.

**Location is 2-D only.** `locate_events.py`'s `OUT_COLS` keeps latitude and longitude and nothing else — no depth, no origin time refinement, no uncertainty/RMS. The XCOR grid does span 0–15 km depth (`LOC_GRID["deps"]`), so depth is searched but discarded on write. Timing stays the detection-derived `rounded_start`.

Spatial quality looks sane and tightly clustered on the edifice: median 3.15 km from the summit, 79% inside 5 km, 93% inside 10 km. There is a tail — 2,315 events beyond 20 km, max 168 km — concentrated in px (median 3.68 km but mean 6.57, max 168.6 km vs. su max 38.8 km), which is what you'd expect from quarry blasts outside the network aperture being pulled by the grid edge.

---

## What happened in between — the answer to "are they located"

`locate_events.py:1052` filters the master catalog to `most_common_class.isin(["su","px"])`. So:

- **All 562,634 `eq` events were never sent to location.** They exist only as detections.
- 849,600 su+px events were attempted (matching the 849,636 in the catalog).

Reconstructing the run status from every checkpoint across both run directories:

| status | count | share |
|---|---|---|
| **located** | **128,541** | **15.1%** |
| enveloc_failed | 720,564 | 84.8% |
| no_waveforms | 365 | 0.04% |
| error | 130 | 0.02% |

Success rate by class: **su 15.6%**, **px 12.0%**.

That ~85% failure rate is mostly the `SNR_THRESHOLD = 5.0` gate in `filter_low_snr_traces` — envelope cross-correlation needs enough surviving traces, and `n_traces_used` in the located file drops to a median of 4 from a median `num_stations` of 6, so on average a third of detecting stations are thrown out per event even among successes. `enveloc_failed` bundles "too few traces survived SNR" and "XCOR returned nothing" together, so the two aren't separable from the output as it stands.

---

## Summary

**1.41 M detections, of which 128,541 (9.1% of all detections, 15.1% of the su+px subset) carry an epicenter — latitude and longitude only, no depth and no uncertainty. Earthquakes are detected but never located.**
