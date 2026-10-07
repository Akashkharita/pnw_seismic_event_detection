#!/usr/bin/env python
"""
Locate every event at SEVERAL signal-to-noise thresholds and store all of them.

WHY A SEPARATE SCRIPT
---------------------
The SNR threshold is the LAST thing that happens before the inversion. The
pipeline is:

    1. fetch waveforms                 expensive, once per (event, freq)
    2. response removal + envelope     expensive, once per (event, freq)
    3. noise median per station        cheap
    4. SNR mask                        cheap   <-- the threshold acts HERE
    5. grid search inversion           expensive, THE only per-threshold cost

So N thresholds do NOT cost N full runs. Steps 1-3 are done once and shared;
only step 5 repeats. This script does exactly that, which is why it calls
create_masked_streams / parallel_grid_locs directly instead of going through
all_amp_locate.run_amp_config (which fuses 1-5 and writes the DB at the end,
with one threshold baked in).

AND MOST OF EVEN THAT IS AVOIDABLE
----------------------------------
Different thresholds usually select the SAME set of stations, because the
per-station SNR values cluster tightly (measured on 358 pre-2018 solutions:
p25 0.88, p50 0.98, p75 1.09). An 8-rung ladder produced only 1.79 DISTINCT
station sets per solution on average, max 4 -- i.e. 78% of the naive
inversions are recomputing an identical problem. This script therefore
deduplicates by station set and inverts once per distinct set, mapping every
threshold that yields that set onto the same solution.

Measured on this machine, per (event, freq): prep ~4.7 s, inversion ~4.9 s
(roughly 1:1 -- the inversion is NOT the cheap part). So for a 5-rung ladder:
    naive          5 x (4.7 + 4.9)            = 48 s
    shared prep    4.7 + 5 x 4.9              = 29 s
    + dedup        4.7 + 1.8 x 4.9            = 13.5 s   <-- this script
against 9.6 s for a single-threshold run: the whole ladder costs ~1.4x one run.

STORAGE
-------
amp_loc.snr_thresh already exists and is already written from the Catalog, so
each threshold's solutions land in the same table distinguished by that column;
no schema change. Read back with
    amploc_results.py --amp-method-id <id>   (then filter on snr_thresh)
Per-station rows keep going to station_amp_loc, whose `snr` column this repo
started populating on 2026-09-09.

Requires the config to set `snr_gate: false` -- the sweep needs the UNMASKED
corrected stream plus tr.stats.amploc_noise, which is exactly what that flag
produces.
"""

import argparse
import csv
import multiprocessing as mp
import os
import re
import sqlite3
import sys
import time
from collections import defaultdict

import numpy as np
import pandas as pd
from loguru import logger
from obspy import Stream, UTCDateTime

RUNLOG_FIELDS = [
    "event_id", "rounded_start", "status", "n_thresholds", "n_inversions",
    "n_locs", "elapsed_s", "logged_at",
]


def parse_station_list(raw):
    """Station codes out of the catalog's detecting_stations cell.

    Stringified numpy array, e.g. "['LO2' 'LON' 'STAR']" -- neither JSON nor a
    Python literal, so split on anything that is not a station-code character.
    """
    if raw is None:
        return []
    text = str(raw).strip()
    if not text or text.lower() in ("nan", "none"):
        return []
    return [t for t in re.split(r"[^A-Za-z0-9]+", text) if t]


def restrict_nslc(all_nslc, stations):
    want = {s.upper() for s in stations}
    return [n for n in all_nslc if n.split(".")[1].upper() in want]


def surviving_stations(stream, t, thresh):
    """Trace ids whose picked sample is at least `thresh` x the noise median.

    Mirrors what locgrid.parallel_grid_locs does when it picks an amplitude:
    slice one sample at t, take its max, compare against the (correction-
    rescaled) noise median stashed on the trace by amp_noise.apply_s2n_mask.
    Returned as a frozenset so it can key the dedup cache.
    """
    out = []
    for tr in stream:
        noise = tr.stats.get("amploc_noise", None)
        if not noise:
            continue
        samp = tr.slice(starttime=t - 5, endtime=t + 5, nearest_sample=False)
        if len(samp.data) != 1:
            continue
        try:
            amp = float(samp.max())
        except (TypeError, ValueError):
            continue
        if not np.isfinite(amp):
            continue
        if amp >= thresh * float(noise):
            out.append(tr.id)
    return frozenset(out)


def load_done(run_log, workers):
    """event_ids already recorded, across the run log and every shard.

    A 128k-event run spans many hours, so it has to be restartable: without
    this a restart recomputes everything and inserts a second copy of every
    solution.
    """
    done = set()
    for p in set(shard_paths(run_log, workers) + [run_log]):
        if not os.path.exists(p):
            continue
        try:
            prev = pd.read_csv(p)
        except Exception:
            continue
        if "event_id" in prev.columns:
            done |= set(prev["event_id"].astype(str))
    return done


def purge_event(cnx, start_times, amp_method_id):
    """Delete anything already stored for these pick times at this method id.

    Makes each event idempotent. An event killed between its DB write and its
    run-log line would otherwise be reprocessed on resume and stored twice --
    up to `workers` events per interruption. Cheap: start_time is indexed.
    """
    if not start_times:
        return 0
    qs = ",".join("?" * len(start_times))
    args = list(start_times) + [amp_method_id]
    keys = [r[0] for r in cnx.execute(
        f"SELECT event_key FROM amp_loc WHERE start_time IN ({qs}) "
        f"AND amp_method_id = ?", args)]
    if not keys:
        return 0
    kq = ",".join("?" * len(keys))
    cnx.execute(
        f"DELETE FROM station_amp_loc WHERE rowid IN "
        f"(SELECT amp_key FROM loc_to_amp WHERE event_key IN ({kq}))", keys)
    cnx.execute(f"DELETE FROM loc_to_amp WHERE event_key IN ({kq})", keys)
    cnx.execute(f"DELETE FROM amp_loc WHERE event_key IN ({kq})", keys)
    cnx.commit()
    return len(keys)


def shard_paths(run_log, workers):
    if workers <= 1:
        return [run_log]
    stem, ext = os.path.splitext(run_log)
    return [f"{stem}.w{i}{ext}" for i in range(workers)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--run-log", required=True)
    ap.add_argument("--thresholds", default="0.0,0.5,0.8,1.0,1.2",
                    help="Comma-separated SNR thresholds. Measured dynamic range "
                         "on the pre-2018 sample is ~0.5-1.2: snr>=2.0 left ZERO "
                         "events with 2 stations, so rungs above ~1.2 are wasted "
                         "compute on this data.")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pre-buffer", type=float, default=5.0)
    ap.add_argument("--restrict-to-enveloc-stations", action="store_true",
                    help="Locate on the stations the catalog's detecting_stations "
                         "column lists. NOTE that is the DETECTION set, a superset "
                         "of what enveloc's location used (only n_traces_used, a "
                         "count, was ever recorded).")
    ap.add_argument("--no-dedup", action="store_true",
                    help="Invert once per threshold even when the station set is "
                         "identical. Only for measuring what dedup saves.")
    ap.add_argument("--no-resume", action="store_true",
                    help="Reprocess events already present in the run log. Off "
                         "by default: a long run must be restartable.")
    ap.add_argument("--max-cache-days", type=int, default=1,
                    help="Whole-UTC-day waveform memo depth (DayCache from "
                         "run_amploc_batch). At ~23 events/day over the full "
                         "catalog this turns per-event fetches into per-day ones.")
    ap.add_argument("--no-cache", action="store_true", help="disable the day cache")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes. Whole UTC DAYS are partitioned and "
                         "never split, so a day's waveforms are fetched by one "
                         "worker only; shards <run-log>.wI.csv are written.")
    ap.add_argument("--commit-every", type=int, default=0,
                    help="Commit every N location rows instead of per row "
                         "(amp_loc_to_db's default). 0 = per-row, THE DEFAULT, "
                         "because batching is a PESSIMISATION under --workers > 1: "
                         "a long-held write transaction serialises every other "
                         "worker behind SQLite's lock. Measured on 12 events with "
                         "12 workers: --commit-every 200 took 133.5 s and produced "
                         "`database is locked` failures, --commit-every 0 took "
                         "44.5 s with none. With WAL + synchronous=NORMAL "
                         "(harden_sqlite) a per-row commit is cheap. Only worth "
                         "raising for --workers 1.")
    ap.add_argument("--log-level", default="WARNING")
    args = ap.parse_args()

    thresholds = [float(x) for x in args.thresholds.split(",") if x.strip()]

    logger.remove()
    logger.add(sys.stderr, level=args.log_level,
               format="<green>{time:HH:mm:ss}</green> | {message}")

    df = pd.read_csv(args.catalog)
    df["evt_time"] = pd.to_datetime(df["rounded_start"], format="mixed", utc=True)
    df = df.sort_values("evt_time").reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
    df["day"] = df["evt_time"].dt.strftime("%Y-%m-%d")

    shards = shard_paths(args.run_log, args.workers)
    n_all = len(df)
    if not args.no_resume:
        done = load_done(args.run_log, args.workers)
        if done:
            df = df[~df["event_id"].astype(str).isin(done)]
    print(f"catalog {args.catalog}: {n_all} events, "
          f"{n_all - len(df)} already logged, {len(df)} to do")
    if df.empty:
        print("nothing to do")
        return
    if args.workers <= 1:
        run_partition(args, df, shards[0], 0, thresholds)
        return

    # Partition whole DAYS, balancing event counts, so the day cache and the
    # per-day waveform fetch are never duplicated across workers.
    by_day = {d: g for d, g in df.groupby("day")}
    buckets = [[] for _ in range(args.workers)]
    loads = [0] * args.workers
    for d in sorted(by_day, key=lambda k: -len(by_day[k])):
        i = loads.index(min(loads))
        buckets[i].append(d)
        loads[i] += len(by_day[d])

    ctx = mp.get_context("spawn")
    procs = []
    for i, bucket in enumerate(buckets):
        if not bucket:
            continue
        part = pd.concat([by_day[d] for d in bucket]).sort_values("evt_time")
        pr = ctx.Process(target=run_partition,
                         args=(args, part, shards[i], i, thresholds), daemon=False)
        pr.start()
        procs.append(pr)
        print(f"worker {i}: {len(bucket)} days, {len(part)} events -> {shards[i]}")
    for pr in procs:
        pr.join()
    print(f"all workers finished; shards: {' '.join(shards)}")


def run_partition(args, df, shard_path, worker_id, thresholds):
    logger.remove()
    logger.add(sys.stderr, level=args.log_level,
               format="<green>{time:HH:mm:ss}</green> | w%d | {message}" % worker_id)

    import amploc_pnwstore
    from amploc.interface_helper import load_config, get_paths, create_data_paths
    # WAL + busy_timeout. Without this, --workers > 1 combined with
    # --commit-every (which deliberately holds the write transaction open across
    # many rows) makes the second writer raise "database is locked" instead of
    # queueing: the 2-worker smoke run logged 2 events as `error` that succeeded
    # when re-run alone. amp_db_tools.get_db_connection only retries connect(),
    # not commit/execute.
    from run_amploc_batch import harden_sqlite
    harden_sqlite()

    config = load_config(args.config)
    if any(str(x).strip().upper() == "PNWSTORE" for x in config.get("wave_source", [])):
        amploc_pnwstore.install()
    paths = get_paths(config)
    create_data_paths(paths)

    if config.get("snr_gate", True):
        sys.exit("ERROR: this sweep needs snr_gate: false in the config, so that "
                 "the corrected stream reaches it unmasked with the noise median "
                 "on tr.stats.amploc_noise. Use rainier_config_nogate.yaml.")

    from amploc.lib.calc import amp_helper
    from amploc.lib.calc.amp_processing import create_masked_streams
    from amploc.lib.calc.all_amp_locate import check_edge_catalog
    from amploc.lib.calc.catalog import Catalog
    from amploc.lib.calc.locgrid import LocGrid, parallel_grid_locs
    from amploc.lib.utils import amp_db_tools

    # Same whole-UTC-day waveform memo the batch runner uses. Events are walked
    # day by day below so the cache is dropped exactly once per day.
    day_cache = None
    if not args.no_cache:
        from run_amploc_batch import DayCache, install_day_cache
        day_cache = DayCache(max_days=args.max_cache_days)
        install_day_cache(day_cache)

    full_nslc = list(config["nslc"])
    sara_int = int(config["sara_int"])
    _, chans = amp_helper.read_sta_info_config(config)

    grd = LocGrid(clon=config["grid_center_lon"], clat=config["grid_center_lat"],
                  depth=config["dep"], xdim=config["xdim"], ydim=config["ydim"],
                  zdim=config["zdim"], xdelta=config["xdelta"],
                  ydelta=config["ydelta"], zdelta=config["zdelta"],
                  chans=chans, rotate=config.get("rotate", 0.0))
    if not grd.load(directory=paths["run_path"]):
        grd.get_radius_grid()
        grd.save(directory=paths["run_path"])

    new_log = not os.path.exists(shard_path) or os.path.getsize(shard_path) == 0
    fh = open(shard_path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=RUNLOG_FIELDS)
    if new_log:
        writer.writeheader()
        fh.flush()

    # One connection for the whole run. amp_db_tools.amp_loc_to_db commits per
    # row (twice per station), so at 128k events x 2 freqs x N thresholds the
    # inserts dominate if a connection is opened and torn down per solution.
    cnx = amp_db_tools.get_db_connection(paths["db_path"])
    cnx.row_factory = sqlite3.Row

    n_inv_total = n_naive_total = 0
    t_prep_total = t_loc_total = 0.0
    pending = 0

    if "day" not in df.columns:
        df = df.assign(day=df["evt_time"].dt.strftime("%Y-%m-%d"))
    ordered = []
    for day, g in df.groupby("day", sort=True):
        ordered.append((day, list(g.itertuples())))

    for day, day_rows in ordered:
        if day_cache is not None:
            day_cache.drop_all_but(day)
        for r in day_rows:
            ev_t = UTCDateTime(r.evt_time.to_pydatetime())
            sig_start = ev_t - args.pre_buffer
            sig_stop = sig_start + sara_int
            noise_start = sig_start - config["noise_window"]
            noise_stop = sig_start

            if args.restrict_to_enveloc_stations:
                subset = restrict_nslc(full_nslc,
                                       parse_station_list(getattr(r, "detecting_stations", "")))
                config["nslc"] = subset if subset else list(full_nslc)

            t0 = time.time()
            status = "ok"
            n_inv = n_locs = 0
            purge_event(cnx,
                        [(sig_start + i * sara_int).strftime("%Y-%m-%d %H:%M:%S")
                         for i in range(int((sig_stop - sig_start) / sara_int))],
                        config["amp_method_id"])
            try:
                for freq in config["freq"]:
                    tp = time.time()
                    stream = create_masked_streams(
                        signal_start=sig_start, signal_stop=sig_stop,
                        noise_start=noise_start, noise_stop=noise_stop,
                        freq=freq, config=config, write_db=False, plot_envelopes=False)
                    t_prep_total += time.time() - tp
                    if stream is None or len(stream) == 0:
                        continue

                    times = [sig_start + i * sara_int
                             for i in range(int((sig_stop - sig_start) / sara_int))]

                    for nowt in times:
                        # Map each threshold to the station set it selects, then
                        # invert once per DISTINCT set.
                        # Group the ladder by the station set each rung selects.
                        # --no-dedup keeps them separate so the saving is measurable.
                        by_set = defaultdict(list)
                        for th in thresholds:
                            by_set[surviving_stations(stream, nowt, th)].append(th)
                        n_naive_total += len(thresholds)
                        if args.no_dedup:
                            work = [(sset, [th]) for sset, ths in by_set.items()
                                    for th in ths]
                        else:
                            work = list(by_set.items())

                        inv_cache = {}
                        for staset, ths in work:
                            if len(staset) < int(config["min_stas"]):
                                continue
                            key = staset if not args.no_dedup else (staset, ths[0])
                            if key not in inv_cache:
                                sub = Stream([tr for tr in stream if tr.id in staset])
                                tl = time.time()
                                loc, loc_sub = parallel_grid_locs(
                                    nowt, sub, None, grd.latvec, grd.lonvec, grd.depvec,
                                    freq, config["beta"][0], config["Q"][0],
                                    config["wavetype"], grd.rad_dict, config=config,
                                    subset_grid=config["subset_grid"],
                                    xdim=config["xdim"], ydim=config["ydim"],
                                    zdim=config["zdim"], xdelta=config["xdelta"],
                                    ydelta=config["ydelta"], zdelta=config["zdelta"],
                                    ndelta=config["n_delta"], decfacdelta=config["decfac_delta"],
                                    loop_amps=config["loop_amps"], num_stas=config["num_stas"],
                                    amp_search_percent=config["amp_search_percent"],
                                    n_amp_loop=config["n_amp_loop"],
                                    calc_residual_planes=False,
                                    residual_calc=config["res_method"],
                                    r_threshold=config["r_threshold"],
                                    cull_residuals=config["cull_residuals"],
                                    pearson_threshold=config["pearson_threshold"],
                                    cull_leverage=config["cull_leverage"],
                                    cooks_threshold=config["cooks_threshold"],
                                    percent_threshold=config["percent_threshold"],
                                    restrict_slope=config["restrict_slope"],
                                    min_stas=int(config["min_stas"]))
                                t_loc_total += time.time() - tl
                                n_inv += 1
                                n_inv_total += 1
                                inv_cache[key] = loc_sub
                            loc_sub = inv_cache[key]
                            if not loc_sub.time:
                                continue

                            # One DB row per threshold that maps to this set, so the
                            # ladder is queryable even though it was inverted once.
                            for th in ths:
                                cat = Catalog()
                                cat.freq = freq
                                cat.beta = config["beta"][0]
                                cat.Q = config["Q"][0]
                                cat.wavetype = config["wavetype"]
                                cat.method_key = config["method_key"]
                                cat.method = config["res_method"]
                                cat.snr_thresh = th
                                cat.duration = sara_int
                                cat.amp_method_id = config["amp_method_id"]
                                cat.append(loc_sub)
                                if config["edge_check"]:
                                    cat = check_edge_catalog(cat, grd, check_depth=True)
                                for event in cat:
                                    amp_db_tools.amp_loc_to_db(
                                        cnx, event, duration=sara_int,
                                        Q=config["Q"][0], beta=config["beta"][0],
                                        freq=freq, wavetype=config["wavetype"],
                                        snrthresh=th, corr_method_key=config["method_key"],
                                        amp_method_id=config["amp_method_id"],
                                        method=config["res_method"],
                                        Region=config["region"],
                                        commit=(args.commit_every == 0))
                                    n_locs += 1
                                    pending += 1
                                    if args.commit_every and pending >= args.commit_every:
                                        cnx.commit()
                                        pending = 0
            except SystemExit:
                status = "no_data"
            except Exception as exc:
                # WARNING, not DEBUG: a failed event is a real result and the
                # default --log-level WARNING was hiding every one of them (a
                # 12-worker 400-event run logged 98 `error` events with an
                # empty log, which cost a diagnostic cycle).
                logger.warning(
                    f"{r.event_id}: {type(exc).__name__}: {exc}"
                )
                status = "error"

            if status == "ok" and n_locs == 0:
                status = "no_location"

            writer.writerow({
                "event_id": str(r.event_id), "rounded_start": r.rounded_start,
                "status": status, "n_thresholds": len(thresholds),
                "n_inversions": n_inv, "n_locs": n_locs,
                "elapsed_s": round(time.time() - t0, 2),
                "logged_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            })
            fh.flush()

    cnx.commit()
    cnx.close()
    fh.close()
    saved = 1 - (n_inv_total / n_naive_total) if n_naive_total else 0
    print(f"\nthresholds            : {thresholds}")
    print(f"naive inversions      : {n_naive_total}")
    print(f"inversions actually run: {n_inv_total}  ({100*saved:.0f}% saved by dedup)")
    print(f"prep time total       : {t_prep_total:8.1f} s  (shared across all thresholds)")
    print(f"inversion time total  : {t_loc_total:8.1f} s  (the per-threshold cost)")
    if t_prep_total:
        print(f"prep : inversion      = 1 : {t_loc_total/t_prep_total:.2f}")


if __name__ == "__main__":
    main()
