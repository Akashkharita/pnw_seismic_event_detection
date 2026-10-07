#!/usr/bin/env python
"""Review section 6.3 -- minimum-N gate on station corrections.

WHY
---
calc-corrections emits a correction for every station it can form a ratio for,
with no lower bound on how many observations went into it. In the Rainier run
that ranges from CC.OBSR with 269 events down to CC.CRYS with 1. A median of a
handful of ratios is not a site term, it is noise, and applying it as one
distorts every downstream amplitude location.

The correction file already carries an observation count in column 4, and the
web app displays it -- but nothing in the location path reads it. apply_
correction_file() parses the field into `nowobs` and then ignores it
(amp_correct.py:1324), so a 1-observation station is applied with exactly the
same authority as a 269-observation one.

The DB schema (coda_corr: corr_key, scnl, coda_corr_average, nobs, center_freq,
method_key) has no flag column, and the file format is a fixed 4-column TSV
that apply_correction_file() splits positionally, so an extra column or a
comment marker would break the reader. There is therefore no supported way to
FLAG a row -- exclusion is the only mechanism the format allows.

So: the database keeps every row (nothing is destroyed, the full result stays
queryable by method_key), and the gate is applied when the correction FILE is
written. The ungated file is preserved alongside, and every exclusion is logged
to an audit file with its counts, per the section 7.1 lesson that silent
failures are what cost us the most time.

GATE BASIS
----------
n_own  = distinct events where the station itself has a qualifying measurement.
n_ref  = distinct events where the station AND the reference station both do.

The correction is a ratio against the reference (amp_correct.py:663, a pandas
division aligned on origin time), so only events present at BOTH contribute --
n_ref is the count that actually constrains the value. n_own is what the review
tabulated and is the specified basis, so it is the default here, but n_ref is
always reported next to it because for many stations it is materially smaller
(e.g. CC.CARB at 1.5 Hz: n_own 115, n_ref 66).
"""

import argparse
import glob
import os
import re
import shutil
import sys
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
sys.path.insert(0, HERE)

from station_nev import compute, load_cfg  # noqa: E402

DEFAULT_CFG = os.path.join(SRC, "amploc-1.0.0", "config", "rainier_config.yaml")
DEFAULT_DB = os.path.join(SRC, "amploc-1.0.0", "data", "rainier", "amp_rainier.db")
CORR_DIR = os.path.join(SRC, "amploc-1.0.0", "data", "rainier", "corrections")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=DEFAULT_CFG)
    ap.add_argument("--db", default=DEFAULT_DB)
    ap.add_argument("--corr-dir", default=CORR_DIR)
    ap.add_argument("--min-n", type=int, default=20)
    ap.add_argument("--basis", choices=["n_own", "n_ref"], default="n_own")
    ap.add_argument("--method-key", type=int, default=None,
                    help="only gate files for this method_key (default: all found)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    counts, ok_events = compute(args.db, cfg)

    pattern = (f"*Corrections_M{args.method_key}_*.txt" if args.method_key
               else "*Corrections_M*_*.txt")
    files = [f for f in sorted(glob.glob(os.path.join(args.corr_dir, pattern)))
             if not f.endswith(".ungated")]
    if not files:
        print(f"no correction files matching {pattern} in {args.corr_dir}")
        return 1

    audit_path = os.path.join(args.corr_dir, "corrections_gate_audit.txt")
    audit = [
        f"# minimum-N gate on station corrections (review section 6.3)",
        f"# generated {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}",
        f"# gate: {args.basis} >= {args.min_n}",
        f"# window: {cfg['corr_start_date']} .. {cfg['corr_end_date']}, "
        f"{cfg['corr_min_radius']}-{cfg['corr_max_radius']} km, s2n>={cfg['s2n']}, "
        f"elapsed={cfg['corr_elapsed_time']}",
        f"# reference station: {cfg['ref_sta']}",
        f"# events in window: {len(ok_events)}",
        f"#",
        f"# n_own = events measured at this station",
        f"# n_ref = events measured at this station AND the reference "
        f"(this is what the ratio actually uses)",
        f"#",
        f"# {'file':<44}{'scnl':<18}{'freq':>6}{'n_own':>7}{'n_ref':>7}{'corr':>9}  action",
    ]
    kept = dropped = 0
    for path in files:
        m = re.search(r"Corrections_M(\d+)_([0-9.]+)\.txt$", os.path.basename(path))
        if not m:
            continue
        freq = float(m.group(2))
        out_lines = []
        with open(path) as fh:
            for line in fh:
                parts = line.rstrip("\n").split("\t")
                if len(parts) < 4:
                    continue
                scnl, corr = parts[0], parts[1]
                c = counts.get((scnl, freq), {"n_own": 0, "n_ref": 0})
                n = c[args.basis]
                if n >= args.min_n:
                    out_lines.append(line)
                    kept += 1
                    action = "keep"
                else:
                    dropped += 1
                    action = "DROP"
                if action == "DROP":
                    audit.append(
                        f"  {os.path.basename(path):<44}{scnl:<18}{freq:>6}"
                        f"{c['n_own']:>7}{c['n_ref']:>7}{corr:>9}  {action}"
                    )
        if args.dry_run:
            continue
        ungated = path + ".ungated"
        if not os.path.exists(ungated):
            shutil.copy2(path, ungated)  # keep the unfiltered result recoverable
        with open(path, "w") as fh:
            fh.writelines(out_lines)

    audit.append("")
    audit.append(f"# kept {kept} rows, dropped {dropped} rows across {len(files)} files")
    text = "\n".join(audit)
    print(text)
    if not args.dry_run:
        with open(audit_path, "w") as fh:
            fh.write(text + "\n")
        print(f"\nwrote {audit_path}")
        print(f"unfiltered originals preserved as *.txt.ungated")
    else:
        print("\n(dry run -- nothing written)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
