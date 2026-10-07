#!/usr/bin/env python
"""
run_amploc_batch.py -- batch Amploc amplitude locations over a QuakeXNet catalog.

Locates every event in a QuakeXNet catalog CSV (e.g. enveloc_located_all.csv)
with Amploc, writing results to the region's amp_loc table and an event_id
<-> timestamp run log for a clean join afterwards.

Why this exists instead of looping the `amploc calc-locations` CLI:

  * calc_locations.py reads config["signal_start"] into the located window AND
    into the on-disk run path (interface_helper.get_paths). Rewriting the config
    key per event would therefore create one run directory per event (~115k
    dirs x 3 subdirs). Calling run_amp_config() directly lets us hold the config
    key FIXED (so paths stay put) while passing the real per-event window as
    arguments -- the two roles are separate at this level.

  * Waveforms can be fetched once per UTC calendar day instead of once per
    event. amploc requests data per (nslc, window) via
    waveform_utils._get_waveforms_from_source; we memoise that on
    (nslc, UTC day), fetch the whole day once, and slice each request out of it.
    With ~115k events over ~5.7k days that is ~20x fewer archive reads, and it
    also collapses the 6 per-frequency passes each event makes into one fetch.

  * It is resumable: every completed event_id is appended to --run-log, and a
    restart skips what is already there.

Window / sara_int contract
--------------------------
amploc emits one location per sara_int step across the signal window
(all_amp_locate.py: `range(int((signal_stop - signal_start) / saraint))`).
This script therefore sets signal_stop = signal_start + sara_int so that each
event yields exactly ONE location per frequency. The window length is derived
from the config's sara_int and is never set independently -- they cannot drift.

Note that amp_loc still gets one row per frequency in config["freq"]
(6 by default), distinguished by the `freq` column.

Usage
-----
    export WORKING_DIR=/path/to/amploc-1.0.0
    python run_amploc_batch.py \
        --config amploc-1.0.0/config/rainier_config.yaml \
        --catalog ../data/catalog_output/enveloc_located_all.csv \
        --run-log amploc_run_log.csv
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import signal
import sys
import time
from collections import OrderedDict, defaultdict
from datetime import datetime, timezone

# Silence amploc's per-event tqdm bars; with ~115k events they would dominate
# the log. Must be set before amploc imports tqdm.
os.environ.setdefault("TQDM_DISABLE", "1")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import pandas as pd  # noqa: E402
from obspy import Stream, UTCDateTime  # noqa: E402
from loguru import logger  # noqa: E402

DBKEY_FMT = "%Y-%m-%d %H:%M:%S"

# ---------------------------------------------------------------------------
# Day cache
# ---------------------------------------------------------------------------


class DayCache:
    """Memoise whole-UTC-day waveform fetches on (source, nslc, day).

    The source MUST be part of the key. amploc tries wave_source entries in
    order and calls _get_waveforms_from_source once per source; keying on
    (nslc, day) alone meant PNWSTORE's empty result for a day it does not
    cover was cached and then returned for the EARTHSCOPE attempt, so the
    fallback was never queried. Every event after PNWSTORE's coverage ends
    (2023 onward) then saw "No data from any source" and hit the sys.exit(1)
    in waveform_utils.py:1295, killing the worker.

    amploc asks for a few tens of seconds at a time, many times per day of
    catalog. We fetch the enclosing calendar day once per station and slice
    every later request out of memory. Only `max_days` days are held at a
    time, so peak memory stays bounded while the batch walks forward in time.
    """

    def __init__(self, max_days=1):
        self.max_days = max_days
        self._store = OrderedDict()  # (source, nslc, day_iso) -> Stream
        self.hits = 0
        self.misses = 0
        self.fetch_seconds = 0.0

    @staticmethod
    def _days_spanned(t1, t2):
        day = UTCDateTime(t1.year, t1.month, t1.day)
        out = []
        while day < t2:
            out.append(day)
            day += 86400
        return out or [UTCDateTime(t1.year, t1.month, t1.day)]

    def get(self, nslc, t1, t2, fetch, source=""):
        """Return a Stream covering [t1, t2], fetching whole days as needed."""
        combined = Stream()
        for day in self._days_spanned(t1, t2):
            key = (str(source), nslc, day.strftime("%Y-%m-%d"))
            if key in self._store:
                self.hits += 1
                self._store.move_to_end(key)
                st = self._store[key]
            else:
                self.misses += 1
                t0 = time.time()
                try:
                    st = fetch(nslc, day, day + 86400)
                except Exception as exc:
                    logger.debug(f"day fetch failed {source} {nslc} {key[2]}: {exc}")
                    st = Stream()
                self.fetch_seconds += time.time() - t0
                self._store[key] = st
                self._evict()
            if st:
                combined += st

        if not combined:
            return Stream()
        # slice() is a view; copy so downstream in-place processing (detrend,
        # filter, response removal) cannot corrupt the cached day.
        out = combined.slice(t1, t2).copy()
        return out

    def _evict(self):
        # Keys are (source, nslc, day); bound on distinct days, not stations.
        while len({k[2] for k in self._store}) > self.max_days:
            self._store.popitem(last=False)

    def drop_all_but(self, day_iso):
        for key in [k for k in self._store if k[2] != day_iso]:
            del self._store[key]

    def stats(self):
        total = self.hits + self.misses
        rate = (100.0 * self.hits / total) if total else 0.0
        return f"cache {self.hits}/{total} hits ({rate:.1f}%), {self.fetch_seconds:.0f}s fetching"


def install_day_cache(cache):
    """Wrap waveform_utils._get_waveforms_from_source with the day cache."""
    from amploc.lib.utils import waveform_utils as wu

    original = wu._get_waveforms_from_source

    def patched(nslc, t1, t2, source, source_type, metadata_sources=None,
                metadata_cache_dir=None, save_cache=True, default_port=16022):
        def fetch(_nslc, _t1, _t2):
            # save_cache=False: the per-window pickle cache is keyed on the
            # exact (t1, t2, nslc) and would write a file per event per station
            # while never hitting. The day cache replaces it.
            return original(_nslc, _t1, _t2, source, source_type,
                            metadata_sources, metadata_cache_dir,
                            False, default_port)

        return cache.get(nslc, t1, t2, fetch, source=source)

    wu._get_waveforms_from_source = patched
    logger.info("day cache installed on _get_waveforms_from_source")


def harden_sqlite():
    """Make amploc's SQLite connections safe for concurrent writers.

    amp_db_tools.get_db_connection only retries the *connect* call, but under
    parallel workers the "database is locked" error surfaces on commit/execute.
    WAL lets readers and one writer proceed concurrently; busy_timeout makes
    every other writer wait in SQLite's own lock queue instead of raising.
    """
    import sqlite3
    from amploc.lib.utils import amp_db_tools as t

    original = t.get_db_connection

    def patched(db_path, timeout=30):
        conn = original(db_path, timeout=timeout)
        try:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA busy_timeout=120000")
            conn.execute("PRAGMA synchronous=NORMAL")
        except sqlite3.Error:
            pass
        return conn

    t.get_db_connection = patched


# ---------------------------------------------------------------------------
# Catalog / run log
# ---------------------------------------------------------------------------

RUNLOG_FIELDS = [
    "event_id",
    "rounded_start",
    "signal_start_dbkey",
    "signal_stop",
    "status",
    "n_locs",
    "elapsed_s",
    "logged_at",
]


def load_catalog(path, event_class, limit, event_ids, start_date, end_date):
    df = pd.read_csv(path)
    if event_class and "most_common_class" in df.columns:
        df = df[df["most_common_class"] == event_class]
    df["evt_time"] = pd.to_datetime(df["rounded_start"], format="mixed", utc=True)
    if start_date:
        df = df[df["evt_time"] >= pd.Timestamp(start_date, tz="UTC")]
    if end_date:
        df = df[df["evt_time"] < pd.Timestamp(end_date, tz="UTC")]
    if event_ids:
        df = df[df["event_id"].isin(event_ids)]
    df = df.sort_values("evt_time").reset_index(drop=True)
    if limit:
        df = df.head(limit)
    return df


def parse_station_list(raw):
    """Station codes out of the catalog's detecting_stations cell.

    The column is a stringified numpy array, e.g. "['LO2' 'LON' 'STAR']", so it
    is neither JSON nor a Python literal. Split on anything that is not a
    station-code character.
    """
    if raw is None:
        return []
    text = str(raw).strip()
    if not text or text.lower() in ("nan", "none"):
        return []
    return [tok for tok in re.split(r"[^A-Za-z0-9]+", text) if tok]


def restrict_nslc(all_nslc, stations):
    """Subset of `all_nslc` whose station code is in `stations`.

    Keeps every channel variant a station has in the list, because which one
    carries data depends on the epoch (UW.RCM ran EHZ pre-2015 and HHZ from
    2019); the epochs do not overlap, so at most one returns data and no
    station is counted twice in n_sta.
    """
    want = {s.upper() for s in stations}
    return [n for n in all_nslc if n.split(".")[1].upper() in want]


def load_done(run_log):
    if not run_log or not os.path.exists(run_log):
        return set()
    try:
        prev = pd.read_csv(run_log)
    except Exception:
        return set()
    if "event_id" not in prev.columns:
        return set()
    return set(prev["event_id"].astype(str))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def _setup_amploc(args):
    """Import + configure amploc inside whichever process needs it."""
    from amploc.interface_helper import load_config, get_paths, create_data_paths

    config = load_config(args.config)
    if any(str(x).strip().upper() == "PNWSTORE" for x in config.get("wave_source", [])):
        import amploc_pnwstore
        amploc_pnwstore.install()
    harden_sqlite()
    paths = get_paths(config)
    create_data_paths(paths)
    return config, paths


def run_partition(args, rows, shard_path, worker_id, total_events):
    """Locate every event in `rows` (already grouped/sorted), logging to shard_path.

    Runs in its own process when --workers > 1, so the DayCache and all amploc
    state are process-local. Days are never split across workers, so each day
    is fetched exactly once regardless of worker count.
    """
    logger.remove()
    logger.add(sys.stderr, level="INFO",
               format="<green>{time:HH:mm:ss}</green> | w%d | {message}" % worker_id)

    config, paths = _setup_amploc(args)
    from amploc.lib.calc.all_amp_locate import run_amp_config

    cache = None
    if not args.no_cache:
        cache = DayCache(max_days=args.max_cache_days)
        install_day_cache(cache)

    sara_int = int(config["sara_int"])
    full_nslc = list(config["nslc"])
    persistent_noise = bool(config.get("persistant_noise_window"))
    noise_start = noise_stop = None
    if persistent_noise:
        noise_start = UTCDateTime(config["noise_start"])
        noise_stop = UTCDateTime(config["noise_stop"])

    by_day = defaultdict(list)
    for r in rows:
        by_day[r["day"]].append(r)

    new_log = not os.path.exists(shard_path) or os.path.getsize(shard_path) == 0
    fh = open(shard_path, "a", newline="")
    writer = csv.DictWriter(fh, fieldnames=RUNLOG_FIELDS)
    if new_log:
        writer.writeheader()
        fh.flush()

    stopping = {"flag": False}

    def _stop(signum, frame):
        stopping["flag"] = True

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    t_start = time.time()
    n_done = n_ok = n_fail = 0
    n_total = len(rows)

    for day in sorted(by_day):
        if stopping["flag"]:
            break
        if cache is not None:
            cache.drop_all_but(day)
        for r in by_day[day]:
            if stopping["flag"]:
                break
            ev_t = UTCDateTime(r["iso"])
            sig_start = ev_t - args.pre_buffer
            sig_stop = sig_start + sara_int

            # --restrict-to-enveloc-stations: locate each event on the stations
            # the detector saw it on, so amploc and enveloc are compared on the
            # same aperture instead of amploc's full 38-station list.
            # CAVEAT: the catalog records which stations DETECTED the event
            # (detecting_stations) and only a COUNT of what enveloc's location
            # used (n_traces_used) -- the identities of the located-on traces
            # were never written out. This is therefore a superset of enveloc's
            # location set: median 5 detected vs 4 used on the pre-2018 sample.
            if args.restrict_to_enveloc_stations:
                stations = parse_station_list(r.get("stations"))
                subset = restrict_nslc(full_nslc, stations)
                if not subset:
                    logger.debug(
                        f"{r['event_id']}: no nslc left after restriction "
                        f"(detecting_stations={r.get('stations')!r}); using full list"
                    )
                    config["nslc"] = list(full_nslc)
                else:
                    config["nslc"] = subset
            if not persistent_noise:
                noise_start = sig_start - config["noise_window"]
                noise_stop = sig_start

            t0 = time.time()
            status, n_locs = "ok", 0
            try:
                cat, _ = run_amp_config(
                    config=config,
                    signal_start=sig_start,
                    signal_stop=sig_stop,
                    noise_start=noise_start,
                    noise_stop=noise_stop,
                    parallel=False,
                )
                n_locs = len(cat) if cat is not None else 0
                if n_locs == 0:
                    status = "no_location"
            except SystemExit as exc:
                # waveform_utils.py:1295 calls sys.exit(1) when a window has no
                # data at any station. SystemExit derives from BaseException, so
                # `except Exception` let it through and it killed the worker
                # mid-run -- taking with it every row buffered since the last
                # checkpoint flush, with no traceback. Treat it as this event
                # having no data and carry on.
                status = "no_data"
                logger.debug(f"{r['event_id']}: library called sys.exit({exc.code})")
            except Exception as exc:
                status = "error"
                logger.debug(f"{r['event_id']}: {type(exc).__name__}: {exc}")

            writer.writerow({
                "event_id": r["event_id"],
                "rounded_start": r["rounded_start"],
                "signal_start_dbkey": sig_start.strftime(DBKEY_FMT),
                "signal_stop": sig_stop.strftime(DBKEY_FMT),
                "status": status,
                "n_locs": n_locs,
                "elapsed_s": f"{time.time() - t0:.2f}",
                "logged_at": datetime.now(timezone.utc).strftime(DBKEY_FMT),
            })

            n_done += 1
            n_ok += status == "ok"
            n_fail += status != "ok"
            if n_done % args.checkpoint == 0:
                fh.flush()
                os.fsync(fh.fileno())
                rate = n_done / (time.time() - t_start)
                eta = (n_total - n_done) / rate / 3600 if rate else 0
                msg = (f"[checkpoint] {n_done}/{n_total}  {rate:.3f} ev/s  "
                       f"ok={n_ok} fail={n_fail}  eta {eta:.1f}h  day={day}")
                if cache is not None:
                    msg += f"  {cache.stats()}"
                logger.info(msg)

    fh.flush()
    fh.close()
    el = time.time() - t_start
    logger.info(f"worker {worker_id} done: {n_done} events in {el/3600:.2f}h "
                f"({n_done/el if el else 0:.3f} ev/s) ok={n_ok} fail={n_fail}")


def shard_paths(run_log, n):
    if n == 1:
        return [run_log]
    base, ext = os.path.splitext(run_log)
    return [f"{base}.w{i}{ext}" for i in range(n)]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--catalog", required=True)
    ap.add_argument("--run-log", required=True,
                    help="append-only CSV; with --workers N, shards <name>.wI.csv are written")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--class", dest="event_class", default="su")
    ap.add_argument("--event-id", action="append", default=None)
    ap.add_argument("--start-date", default=None)
    ap.add_argument("--end-date", default=None)
    ap.add_argument("--pre-buffer", type=float, default=5.0)
    ap.add_argument("--max-cache-days", type=int, default=1)
    ap.add_argument("--checkpoint", type=int, default=25)
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel processes; days are partitioned, never split")
    ap.add_argument("--restrict-to-enveloc-stations", action="store_true",
                    help="Locate each event only on the stations the catalog's "
                         "detecting_stations column lists for it, so amploc and "
                         "enveloc use the same aperture. Note this is the DETECTION "
                         "set, a superset of the traces enveloc's location used "
                         "(only n_traces_used, a count, was ever recorded).")
    ap.add_argument("--log-level", default="WARNING")
    args = ap.parse_args()

    os.environ.setdefault("AMPLOC_LOG_LEVEL", args.log_level)
    logger.remove()
    logger.add(sys.stderr, level="INFO")

    if not os.environ.get("WORKING_DIR", "").strip():
        logger.error("WORKING_DIR is not set; amploc would prompt interactively. Export it first.")
        sys.exit(1)

    config, paths = _setup_amploc(args)
    sara_int = int(config["sara_int"])

    shards = shard_paths(args.run_log, args.workers)
    done = set()
    for sp in shards + [args.run_log]:
        done |= load_done(sp)

    df = load_catalog(args.catalog, args.event_class, args.limit,
                      set(args.event_id) if args.event_id else None,
                      args.start_date, args.end_date)
    todo = df[~df["event_id"].astype(str).isin(done)]

    logger.info(f"catalog {args.catalog}: {len(df)} events after filtering, "
                f"{len(done)} already logged, {len(todo)} to do")
    logger.info(f"window = sara_int = {sara_int}s, pre-buffer {args.pre_buffer}s, "
                f"noise {'fixed' if config.get('persistant_noise_window') else str(config['noise_window'])+'s trailing'}, "
                f"freqs {config['freq']}")
    logger.info(f"db {paths['db_path']}")
    if len(todo) == 0:
        logger.info("nothing to do")
        return

    rows = [{"event_id": str(r.event_id), "rounded_start": r.rounded_start,
             "iso": r.evt_time.to_pydatetime(),
             "day": r.evt_time.strftime("%Y-%m-%d"),
             "stations": getattr(r, "detecting_stations", "")}
            for r in todo.itertuples()]

    days = sorted({r["day"] for r in rows})
    logger.info(f"{len(rows)} events over {len(days)} UTC days "
                f"({len(rows)/max(len(days),1):.1f} events/day), workers={args.workers}")

    if args.workers == 1:
        run_partition(args, rows, shards[0], 0, len(rows))
        return

    # Partition whole DAYS across workers, balancing event counts, so a day's
    # waveforms are still fetched exactly once.
    counts = defaultdict(int)
    for r in rows:
        counts[r["day"]] += 1
    buckets = [[] for _ in range(args.workers)]
    loads = [0] * args.workers
    for day in sorted(days, key=lambda d: -counts[d]):
        i = loads.index(min(loads))
        buckets[i].append(day)
        loads[i] += counts[day]
    by_day = defaultdict(list)
    for r in rows:
        by_day[r["day"]].append(r)

    import multiprocessing as mp
    ctx = mp.get_context("fork")
    procs = []
    for i, bucket in enumerate(buckets):
        part = [r for d in bucket for r in by_day[d]]
        if not part:
            continue
        p = ctx.Process(target=run_partition,
                        args=(args, part, shards[i], i, len(rows)), daemon=False)
        p.start()
        procs.append(p)
        logger.info(f"worker {i}: {len(bucket)} days, {len(part)} events -> {shards[i]}")

    try:
        for p in procs:
            p.join()
    except KeyboardInterrupt:
        logger.warning("interrupt: signalling workers")
        for p in procs:
            p.terminate()
        for p in procs:
            p.join()
    logger.info(f"all workers finished; shards: {' '.join(shards)}")


if __name__ == "__main__":
    main()
