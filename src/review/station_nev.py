#!/usr/bin/env python
"""Per-station, per-frequency event counts (Nev) behind the coda corrections.

Recomputed from the database rather than reused from the review draft, because
corr_end_date moved from 2025-09-01 to 2026-01-01 (review section 6.4).

Two counts are reported per station-frequency:

  n_own  events where THIS station has a qualifying coda measurement.
         This is the basis used by the per-station table in the review.

  n_ref  events where this station AND the reference station both have one.
         get_coda_corr builds each correction as ratio = sta_amp / ref_amp,
         aligned on origin time (amp_correct.py:663), so a measurement with no
         matching reference measurement is dropped by the pandas division and
         contributes nothing. n_ref is therefore what actually constrains the
         correction; n_own overstates it.

Filters mirror calc_amplitude_corrections exactly: s2n >= config s2n,
elapsed_time in corr_elapsed_time, event within corr_min/max_radius of the
correction centre, origin time in [corr_start_date, corr_end_date).
"""

import argparse
import collections
import json
import math
import os
import sqlite3
import sys

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CFG = os.path.join(HERE, "..", "amploc-1.0.0", "config", "rainier_config.yaml")
DEFAULT_DB = os.path.join(HERE, "..", "amploc-1.0.0", "data", "rainier", "amp_rainier.db")


def load_cfg(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def _dist_km(lat0, lon0, lat, lon):
    a = math.radians(lat0)
    b = math.radians(lat)
    return 111.19 * math.degrees(
        math.acos(
            min(
                1.0,
                math.sin(a) * math.sin(b)
                + math.cos(a) * math.cos(b) * math.cos(math.radians(lon - lon0)),
            )
        )
    )


def compute(db_path, cfg, azimuth_subset=None):
    """Return {(nslc, amp_freq): {"n_own": int, "n_ref": int}} plus the event set used."""
    cnx = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    q = lambda s, a=(): cnx.execute(s, a).fetchall()

    lat0 = cfg["correction_lat"]
    lon0 = cfg["correction_lon"]
    rmin, rmax = cfg["corr_min_radius"], cfg["corr_max_radius"]
    t0 = cfg["corr_start_date"].replace("T", " ")
    t1 = cfg["corr_end_date"].replace("T", " ")

    ok_events = set()
    for ek, lat, lon, otime in q("select event_key, lat, lon, origin_time from event"):
        if lat is None or lon is None:
            continue
        if not (rmin <= _dist_km(lat0, lon0, lat, lon) <= rmax):
            continue
        if not (t0 <= otime < t1):
            continue
        if azimuth_subset is not None and ek not in azimuth_subset:
            continue
        ok_events.add(ek)

    et = tuple(cfg["corr_elapsed_time"])
    rows = q(
        f"""select s.net||'.'||s.sta||'..'||ch.channel, ca.amp_freq, ca.event_key
            from coda_amp ca
            join channels ch using(chan_key)
            join stations s using(sta_key)
            where ca.s2n >= ? and ca.elapsed_time in ({','.join('?' * len(et))})""",
        (cfg["s2n"],) + et,
    )

    own = collections.defaultdict(set)
    for nslc, freq, ek in rows:
        if ek in ok_events:
            own[(nslc, freq)].add(ek)

    ref = cfg["ref_sta"]
    out = {}
    for (nslc, freq), evs in own.items():
        ref_evs = own.get((ref, freq), set())
        out[(nslc, freq)] = {"n_own": len(evs), "n_ref": len(evs & ref_evs)}
    return out, ok_events


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--min-n", type=int, default=20, help="gate: keep if n >= MIN_N")
    ap.add_argument("--basis", choices=["n_own", "n_ref"], default="n_own",
                    help="which count the gate is applied to (review basis is n_own)")
    ap.add_argument("--json-out", default=None)
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    counts, ok_events = compute(args.db, cfg)
    freqs = sorted({f for _, f in counts})
    stations = sorted({s for s, _ in counts},
                      key=lambda s: -max(counts[(s, f)]["n_own"] for f in freqs if (s, f) in counts))

    print(f"corr window : {cfg['corr_start_date']} .. {cfg['corr_end_date']}")
    print(f"radius      : {cfg['corr_min_radius']}-{cfg['corr_max_radius']} km")
    print(f"s2n >= {cfg['s2n']}, elapsed_time in {cfg['corr_elapsed_time']}")
    print(f"reference   : {cfg['ref_sta']}")
    print(f"events in window: {len(ok_events)}")
    print(f"gate        : {args.basis} >= {args.min_n}\n")

    hdr = f"{'NSLC':<18}" + "".join(f"{f:>13}" for f in freqs)
    print(hdr)
    print(f"{'':<18}" + "".join(f"{'own/ref':>13}" for _ in freqs))
    print("-" * len(hdr))
    gated = []
    for s in stations:
        cells = []
        for f in freqs:
            c = counts.get((s, f))
            if c is None:
                cells.append(f"{'-':>13}")
                continue
            mark = " " if c[args.basis] >= args.min_n else "*"
            if c[args.basis] < args.min_n:
                gated.append((s, f, c["n_own"], c["n_ref"]))
            cells.append(f"{c['n_own']:>5}/{c['n_ref']:<5}{mark:>2}")
        print(f"{s:<18}" + "".join(cells))

    print(f"\n* = below gate ({args.basis} < {args.min_n})")
    print(f"\nGATED OUT: {len(gated)} station-frequency pairs")
    by_sta = collections.Counter(s for s, _, _, _ in gated)
    for s, n in by_sta.most_common():
        pairs = [(f, o, r) for ss, f, o, r in gated if ss == s]
        detail = ", ".join(f"{f}Hz(own={o},ref={r})" for f, o, r in sorted(pairs))
        print(f"  {s:<18} {n}/{len(freqs)} bands: {detail}")

    fully = [s for s, n in by_sta.items() if n == len(freqs)]
    print(f"\nstations gated in ALL bands (no correction at all): {sorted(fully) or 'none'}")

    if args.json_out:
        payload = {
            "config": {k: cfg[k] for k in ("corr_start_date", "corr_end_date",
                                           "corr_min_radius", "corr_max_radius",
                                           "s2n", "corr_elapsed_time", "ref_sta")},
            "basis": args.basis,
            "min_n": args.min_n,
            "counts": {f"{s}|{f}": v for (s, f), v in counts.items()},
            "gated": [{"nslc": s, "freq": f, "n_own": o, "n_ref": r} for s, f, o, r in gated],
        }
        with open(args.json_out, "w") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
        print(f"\nwrote {args.json_out}")


if __name__ == "__main__":
    main()
