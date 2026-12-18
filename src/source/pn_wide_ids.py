"""Run pn_wide.one (PhaseNet P from first arrival to peak, per station) for an id list (8 Dec 2026).
  ~/miniconda3/envs/surface/bin/python src/source/pn_wide_ids.py IDS_FILE OUT_PARQUET
Ids already in OUT_PARQUET are skipped (append)."""
import os, sys
from multiprocessing import Pool
import pandas as pd
import pn_wide


def main():
    ids = open(sys.argv[1]).read().split(); out = sys.argv[2]
    old = pd.read_parquet(out) if os.path.exists(out) else None
    if old is not None:
        ids = [i for i in ids if i not in set(old.id)]
    ids = [i for i in ids if os.path.exists(f"{pn_wide.I3}/{i}.npz")]
    print(len(ids), "events to run", flush=True)
    with Pool(16) as p:
        S = pd.DataFrame([x for y in p.imap(pn_wide.one, ids, chunksize=8) for x in y])
    if old is not None:
        S = pd.concat([old, S], ignore_index=True)
    S.to_parquet(out, index=False); print(S.id.nunique(), "events PN_WIDE_IDS_DONE", flush=True)


if __name__ == "__main__":
    main()
