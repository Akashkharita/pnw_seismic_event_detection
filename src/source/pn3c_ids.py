"""Run pn3c.one (3-component PhaseNet onset features) for a list of su ids (7 Dec 2026).
  ~/miniconda3/envs/surface/bin/python src/source/pn3c_ids.py IDS_FILE OUT_PARQUET
"""
import sys
from multiprocessing import Pool
import pandas as pd
import pn3c


def main():
    ids = open(sys.argv[1]).read().split()
    with Pool(16) as p:
        S = pd.DataFrame([x for y in p.map(pn3c.one, ids, chunksize=4) for x in y])
    num = [c for c in S.columns if c not in ("id", "sta")]
    S.groupby("id")[num].median().reset_index().to_parquet(sys.argv[2], index=False); print(S.id.nunique(), "events PN3C_IDS_DONE", flush=True)


if __name__ == "__main__":
    main()
