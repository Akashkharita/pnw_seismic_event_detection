#!/usr/bin/env python
"""
amploc_results.py -- Phase 6/7: pull Amploc locations back out and compare
them against the existing ENVELOC catalog.

Phase 6 join
------------
amp_loc rows are keyed by `start_time` ('%Y-%m-%d %H:%M:%S', second precision,
no timezone). run_amploc_batch.py records the identical string per event in
amploc_run_log.csv as `signal_start_dbkey`, so the join is a straight string
merge. Do NOT re-derive the timestamp from rounded_start: the runner applies a
--pre-buffer offset, so the two differ by design.

amp_loc holds ONE ROW PER FREQUENCY (config `freq`, 6 by default). This script
collapses them per event with --pick-freq:
  best      -- rank the surviving rows by --pick-by                 [default]
  <number>  -- that frequency only, e.g. --pick-freq 6

ORDER MATTERS: quality filters run BEFORE the per-window collapse. They used
to run after, which meant a window was represented by its highest-R^2 row and
then deleted if that row failed min_stas -- even when the same window had a
well-constrained many-station row available. That is why the config thresholds
returned 0 of 29 windows while 5- and 6-station solutions sat in the table.

Do NOT rank by R^2 alone. The LS fit has ~3 free parameters, so a 3-station
solution is exactly determined and scores R^2 = 1.0 by construction: over the
Stage-D100 table n_sta=3 rows had median R^2 1.000 (89% >= 0.9) and median
8.7 km from the summit, while the single n_sta=8 row scored R^2 0.289 and was
the most accurate solution in the set (3.0 km). R^2 is anti-correlated with
accuracy here, so it is only ever a tie-breaker.

Quality filters are applied HERE, not at calc-locations time:
  --min-stas      minimum n_sta
  --min-residual  minimum R^2 (0.6 is the Amploc paper's own threshold)
  --max-gap       maximum azimuthal gap
  --min-freq      drop low frequencies that carry no distance information.
                  Amploc infers distance from exp(-pi*f*r/(Q*beta)); at 1.5 Hz
                  with Q=200, beta=3.5 that is 0.935 over 10 km -- a 6%
                  amplitude change, smaller than the station-correction
                  scatter, so the misfit surface is flat and the solution
                  drifts to the grid edge. Measured on Stage-D100: 1.5 Hz gave
                  median 13.3 km from the summit and 0/16 within 5 km, while
                  6 Hz gave 3.1 km and 3/4 within 5 km.
  --reject-edge-km  drop solutions this far or further (in either horizontal
                  component) from the grid centre. amploc's own edge_check
                  uses a strict `<` against min(lonvec) + delta, so a solution
                  sitting exactly on the margin survives; 5 Stage-D100 rows sat
                  at exactly dE = -14.5 km on a +/-15 km grid.

Usage
-----
    python amploc_results.py \
        --db amploc-1.0.0/data/rainier/amp_rainier.db \
        --run-log amploc_run_log.csv \
        --catalog ../data/catalog_output/enveloc_located_all.csv \
        --min-stas 5 --min-residual 0.6 --max-gap 200 \
        --out amploc_vs_enveloc.csv
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

SUMMIT_LAT, SUMMIT_LON = 46.85194, -121.76009


def haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = np.radians(np.asarray(lat2) - np.asarray(lat1))
    dl = np.radians(np.asarray(lon2) - np.asarray(lon1))
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(a))


def load_amp_loc(db, amp_method_id=None, res_method=None):
    cnx = sqlite3.connect(db)
    q = "SELECT * FROM amp_loc"
    where, params = [], []
    if amp_method_id is not None:
        where.append("amp_method_id = ?")
        params.append(amp_method_id)
    if res_method is not None:
        where.append("method = ?")
        params.append(res_method)
    if where:
        q += " WHERE " + " AND ".join(where)
    df = pd.read_sql_query(q, cnx, params=params)
    cnx.close()
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", required=True)
    ap.add_argument("--run-log", required=True)
    ap.add_argument("--catalog", required=True, help="enveloc_located_all.csv")
    ap.add_argument("--pick-freq", default="best",
                    help="'best' (rank by --pick-by) or a specific frequency")
    ap.add_argument("--pick-by", default="n_sta",
                    choices=["n_sta", "gap", "residual"],
                    help="primary ranking key for --pick-freq best. "
                         "n_sta (most stations, default), gap (tightest "
                         "azimuthal coverage), or residual (max R^2 -- the "
                         "original behaviour, kept only for comparison; it "
                         "selects degenerate 3-station fits)")
    ap.add_argument("--min-stas", type=int, default=0)
    ap.add_argument("--min-residual", type=float, default=0.0)
    ap.add_argument("--max-gap", type=float, default=360.0)
    ap.add_argument("--min-freq", type=float, default=0.0,
                    help="drop rows with freq below this (km-scale distance "
                         "information vanishes at low frequency)")
    ap.add_argument("--reject-edge-km", type=float, default=0.0,
                    help="drop solutions whose |dE| or |dN| from the grid "
                         "centre is >= this, in km. 0 disables.")
    ap.add_argument("--grid-center-lat", type=float, default=SUMMIT_LAT)
    ap.add_argument("--grid-center-lon", type=float, default=SUMMIT_LON)
    ap.add_argument("--amp-method-id", type=int, default=None)
    ap.add_argument("--out", default=None, help="write the joined table here")
    args = ap.parse_args()

    amp = load_amp_loc(args.db, args.amp_method_id)
    if amp.empty:
        print("amp_loc is empty -- has the batch run yet?", file=sys.stderr)
        sys.exit(1)
    print(f"amp_loc rows                 : {len(amp)}")
    print(f"  distinct start_time        : {amp['start_time'].nunique()}")
    print(f"  freqs present              : {sorted(amp['freq'].dropna().unique())}")

    # ---- quality filters, BEFORE the collapse (see module docstring) ------
    before = len(amp)
    keep = ((amp["n_sta"] >= args.min_stas)
            & (amp["residual"] >= args.min_residual)
            & (amp["gap"] <= args.max_gap)
            & (amp["freq"] >= args.min_freq))
    if args.reject_edge_km > 0:
        dn = (amp["latitude"] - args.grid_center_lat) * 111.19
        de = ((amp["longitude"] - args.grid_center_lon) * 111.32
              * np.cos(np.radians(args.grid_center_lat)))
        on_edge = (de.abs() >= args.reject_edge_km) | (dn.abs() >= args.reject_edge_km)
        keep &= ~on_edge
        print(f"  grid-edge rows rejected    : {int(on_edge.sum())} "
              f"(|dE| or |dN| >= {args.reject_edge_km} km)")
    amp = amp[keep]
    print(f"after quality filter         : {len(amp)} rows "
          f"(dropped {before - len(amp)}; min_stas>={args.min_stas}, "
          f"R2>={args.min_residual}, gap<={args.max_gap}, "
          f"freq>={args.min_freq})")
    print(f"  windows still represented  : {amp['start_time'].nunique()}")

    # ---- collapse per-frequency rows to one row per event window ----------
    if args.pick_freq == "best":
        # Primary key first, then the remaining two as tie-breakers. R^2 is
        # never primary unless explicitly asked for: it rewards degenerate
        # low-station fits (module docstring).
        order = {
            "n_sta":    (["n_sta", "gap", "residual"], [False, True, False]),
            "gap":      (["gap", "n_sta", "residual"], [True, False, False]),
            "residual": (["residual", "n_sta"],        [False, False]),
        }[args.pick_by]
        amp = (amp.sort_values(order[0], ascending=order[1])
                  .groupby("start_time", as_index=False)
                  .first())
        print(f"collapsed by --pick-by={args.pick_by:<8s} : {len(amp)} windows")
    else:
        f = float(args.pick_freq)
        amp = amp[np.isclose(amp["freq"], f)].copy()
        print(f"  restricted to freq={f}     : {len(amp)} rows")
    q = amp
    print(f"one row per window           : {len(q)}")

    # ---- join to event_id via the run log --------------------------------
    import glob as _glob
    rl_files = sorted(_glob.glob(args.run_log)) or [args.run_log]
    base, ext = os.path.splitext(args.run_log)
    rl_files = sorted(set(rl_files + _glob.glob(f"{base}.w*{ext}")))
    runlog = pd.concat([pd.read_csv(f, dtype={"signal_start_dbkey": str})
                        for f in rl_files if os.path.exists(f) and os.path.getsize(f) > 0],
                       ignore_index=True)
    print(f"run log shards read          : {len(rl_files)} -> {len(runlog)} rows")
    runlog = runlog.drop_duplicates("signal_start_dbkey", keep="last")
    j = q.merge(runlog[["event_id", "rounded_start", "signal_start_dbkey", "status"]],
                left_on="start_time", right_on="signal_start_dbkey", how="inner")
    print(f"joined to event_id           : {len(j)}")

    # ---- join to the ENVELOC catalog (Phase 7) ---------------------------
    cat = pd.read_csv(args.catalog)
    m = j.merge(cat[["event_id", "enveloc_latitude", "enveloc_longitude",
                     "dist_from_summit_km", "num_stations", "most_common_class"]],
                on="event_id", how="left")

    m["amploc_dist_from_summit_km"] = haversine_km(
        SUMMIT_LAT, SUMMIT_LON, m["latitude"], m["longitude"])
    m["amploc_vs_enveloc_km"] = haversine_km(
        m["enveloc_latitude"], m["enveloc_longitude"], m["latitude"], m["longitude"])

    # ---- Phase 7 comparison ----------------------------------------------
    attempted = len(runlog)
    print()
    print("=== Phase 7: Amploc vs ENVELOC ===")
    print(f"events attempted (run log)   : {attempted}")
    ok = (runlog["status"] == "ok").sum()
    print(f"  runner status ok           : {ok} ({100*ok/max(attempted,1):.1f}%)")
    print(f"  passing quality filters    : {len(m)} "
          f"({100*len(m)/max(attempted,1):.1f}% of attempted)")
    print(f"  [ENVELOC baseline for su   : 15.6% located]")

    d = m["amploc_vs_enveloc_km"].dropna()
    if len(d):
        print()
        print(f"separation Amploc<->ENVELOC (n={len(d)}), km:")
        for p in (10, 25, 50, 75, 90):
            print(f"    p{p:<3d} {np.percentile(d, p):8.2f}")
        print(f"    mean {d.mean():8.2f}   max {d.max():8.2f}")
        print(f"    within  2 km : {100*(d<2).mean():5.1f}%")
        print(f"    within  5 km : {100*(d<5).mean():5.1f}%")
        print(f"    within 10 km : {100*(d<10).mean():5.1f}%")

    for col, label in (("amploc_dist_from_summit_km", "Amploc"),
                       ("dist_from_summit_km", "ENVELOC")):
        s = m[col].dropna()
        if len(s):
            print(f"  {label:8s} dist from summit: median {s.median():.2f} km, "
                  f"<5 km {100*(s<5).mean():.1f}%, <10 km {100*(s<10).mean():.1f}%")

    if args.out:
        m.to_csv(args.out, index=False)
        print(f"\nwrote {args.out} ({len(m)} rows)")


if __name__ == "__main__":
    main()
