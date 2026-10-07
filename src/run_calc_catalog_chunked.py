#!/usr/bin/env python
"""Segfault-resistant driver for `amploc calc-catalog`.

WHY THIS EXISTS
---------------
A single `calc-catalog` over the whole catalog is one process covering 561
batches.  On 2026-09-06 it took a SIGSEGV (exit 139) at batch 93/561 while
reading waveforms, and everything after batch 93 was lost -- ~16 h of wall
clock for 98 events of coda.  A segfault originates in C code (obspy/numpy
readers), so it cannot be caught with try/except inside the process: the OS
kills the interpreter outright.

The only reliable defence is process isolation plus bisection:

  1. Split the catalog into date chunks and run each in its OWN subprocess.
     A segfault then costs one chunk, not the remainder of the run.
  2. On a segfault, bisect the chunk and retry the halves.  A crash caused by
     one bad waveform gets isolated down to MIN_CHUNK_DAYS, and only that
     sliver is abandoned; its neighbours still complete.
  3. Persist per-chunk outcomes to a state file so a restart resumes instead
     of redoing finished work.
  4. Run children with PYTHONFAULTHANDLER=1 so the next segfault prints the
     Python stack it died on -- the 02:44 crash left no traceback at all.

Progress is durable because calc-catalog writes coda_amp rows to SQLite as it
goes; chunks are independent date ranges, so re-running one is idempotent
enough for our purposes.

Usage
-----
    python run_calc_catalog_chunked.py [--chunk-months 6] [--resume] [--dry-run]
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timedelta, timezone

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
AMPLOC_DIR = os.path.join(HERE, "amploc-1.0.0")
BASE_CONFIG = os.path.join(AMPLOC_DIR, "config", "rainier_config.yaml")
STATE_FILE = os.path.join(HERE, "calc_catalog_chunks.json")

SEGFAULT_CODES = {-11, 139}  # SIGSEGV, and 128+11 as reported through a shell
MIN_CHUNK_DAYS = 15  # do not bisect below this; abandon the sliver instead


def log(msg):
    print(f"[{datetime.now(timezone.utc):%H:%M:%S}] {msg}", flush=True)


def load_state():
    if os.path.exists(STATE_FILE):
        with open(STATE_FILE) as fh:
            return json.load(fh)
    return {"chunks": {}}


def save_state(state):
    tmp = STATE_FILE + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(state, fh, indent=2, sort_keys=True)
    os.replace(tmp, STATE_FILE)  # atomic: a crash never leaves a half-written state


def make_chunks(start, end, months):
    """Split [start, end) into chunks of roughly `months` months."""
    out = []
    cur = start
    while cur < end:
        # timedelta has no month unit; 30.44 d/month is close enough for chunking
        nxt = min(cur + timedelta(days=int(months * 30.44)), end)
        out.append((cur, nxt))
        cur = nxt
    return out


def write_chunk_config(base_cfg, t0, t1):
    """A temp config identical to the base except for the catalog date window."""
    cfg = copy.deepcopy(base_cfg)
    cfg["cat_start_date"] = t0.strftime("%Y-%m-%dT%H:%M")
    cfg["cat_end_date"] = t1.strftime("%Y-%m-%dT%H:%M")
    fd, path = tempfile.mkstemp(
        prefix=f"cfg_{t0:%Y%m%d}_{t1:%Y%m%d}_", suffix=".yaml", dir=AMPLOC_DIR
    )
    with os.fdopen(fd, "w") as fh:
        yaml.safe_dump(cfg, fh, default_flow_style=False, sort_keys=False)
    return path


def run_chunk(cfg_path, log_path):
    """Run one calc-catalog subprocess. Returns its exit code."""
    env = dict(os.environ)
    env["WORKING_DIR"] = AMPLOC_DIR
    # Make the NEXT segfault self-describing: faulthandler dumps the Python
    # stack from the signal handler before the process dies.
    env["PYTHONFAULTHANDLER"] = "1"
    with open(log_path, "ab") as lf:
        proc = subprocess.run(
            [
                sys.executable,
                os.path.join(HERE, "amploc_pnw.py"),
                "calc-catalog",
                "--recalculate",
                cfg_path,
            ],
            cwd=AMPLOC_DIR,
            env=env,
            stdout=lf,
            stderr=subprocess.STDOUT,
        )
    return proc.returncode


def process(t0, t1, base_cfg, state, log_path, depth=0):
    """Run one date window, bisecting it if the child segfaults."""
    key = f"{t0:%Y-%m-%d}_{t1:%Y-%m-%d}"
    prior = state["chunks"].get(key)
    if prior and prior["status"] in ("ok", "abandoned"):
        log(f"{'  ' * depth}SKIP {key} (already {prior['status']})")
        return

    span_days = (t1 - t0).days
    log(f"{'  ' * depth}RUN  {key} ({span_days} d)")
    cfg_path = write_chunk_config(base_cfg, t0, t1)
    started = time.time()
    try:
        rc = run_chunk(cfg_path, log_path)
    finally:
        os.unlink(cfg_path)
    took = time.time() - started

    if rc == 0:
        log(f"{'  ' * depth}OK   {key} in {took / 60:.1f} min")
        state["chunks"][key] = {"status": "ok", "rc": 0, "seconds": round(took)}
        save_state(state)
        return

    if rc in SEGFAULT_CODES:
        if span_days <= MIN_CHUNK_DAYS:
            # Bisected as far as it is worth going. Abandon this sliver so the
            # rest of the catalog still gets processed, and leave a marker so a
            # human can look at exactly this window.
            log(f"{'  ' * depth}POISON {key} segfaults at minimum size -- abandoning")
            state["chunks"][key] = {"status": "abandoned", "rc": rc, "reason": "segfault at min chunk size"}
            save_state(state)
            return
        mid = t0 + (t1 - t0) / 2
        log(f"{'  ' * depth}SEGFAULT in {key} -- bisecting at {mid:%Y-%m-%d}")
        state["chunks"][key] = {"status": "bisected", "rc": rc}
        save_state(state)
        process(t0, mid, base_cfg, state, log_path, depth + 1)
        process(mid, t1, base_cfg, state, log_path, depth + 1)
        return

    # Any other non-zero exit is an ordinary Python-level failure; record it and
    # keep going rather than taking down the whole catalog for one bad window.
    log(f"{'  ' * depth}FAIL {key} rc={rc} (recorded, continuing)")
    state["chunks"][key] = {"status": "failed", "rc": rc}
    save_state(state)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=BASE_CONFIG)
    ap.add_argument("--chunk-months", type=float, default=6.0)
    ap.add_argument("--log", default=os.path.join(AMPLOC_DIR, "calc_catalog.log"))
    ap.add_argument("--fresh", action="store_true", help="ignore previous chunk state")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    with open(args.config) as fh:
        base_cfg = yaml.safe_load(fh)

    start = datetime.fromisoformat(base_cfg["cat_start_date"])
    end = datetime.fromisoformat(base_cfg["cat_end_date"])
    chunks = make_chunks(start, end, args.chunk_months)

    state = {"chunks": {}} if args.fresh else load_state()
    done = sum(1 for c in state["chunks"].values() if c["status"] == "ok")
    log(f"{len(chunks)} chunks of ~{args.chunk_months} months over "
        f"{start:%Y-%m-%d}..{end:%Y-%m-%d} ({done} already ok)")

    if args.dry_run:
        for t0, t1 in chunks:
            print(f"  {t0:%Y-%m-%d} -> {t1:%Y-%m-%d}")
        return

    # Newest first: the recent years have the best station coverage, so a run
    # that is cut short still yields the most useful corrections.
    for t0, t1 in reversed(chunks):
        process(t0, t1, base_cfg, state, args.log)

    counts = {}
    for c in state["chunks"].values():
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    log(f"ALL CHUNKS DONE: {counts}")


if __name__ == "__main__":
    main()
