#!/usr/bin/env python
"""Write the method_key produced by calc-corrections back into the config.

amp_processing.py:453 builds the correction filename from config["method_key"],
not from whatever calc-corrections just wrote. method_key is
coda_corr_method.lastrowid, so it increments on every correction run -- the
config's hardcoded value goes stale the first time corrections are recomputed,
and after the azimuth-subset tests "1" names the NW-only test corrections.

Left alone the location stage would silently use the wrong correction set; and
if the file were merely missing it falls back to a database lookup on the same
stale key (amp_processing.py:230) and then to no corrections at all, logging
only a debug line. Hence this explicit, verified rewrite.
"""

import re
import sys


def main():
    if len(sys.argv) != 3:
        print("usage: set_method_key.py CONFIG METHOD_KEY", file=sys.stderr)
        return 2
    path, mk = sys.argv[1], sys.argv[2]
    if not mk.isdigit():
        print(f"refusing to write non-numeric method_key {mk!r}", file=sys.stderr)
        return 2
    src = open(path).read()
    new, n = re.subn(r"^method_key: *\d+", f"method_key: {mk}", src, count=1, flags=re.M)
    if n != 1:
        print(f"method_key line not found in {path}", file=sys.stderr)
        return 1
    open(path, "w").write(new)
    print(f"config method_key -> {mk}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
