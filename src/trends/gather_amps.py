"""Every event-station amplitude of the relabelled catalog in one table, for event sizes (sizes.py).

Per catalog event and station (relabel days/<date>/qxn.csv, model v13 rows): amp = peak Z 1-20 Hz ground velocity
(m/s) from tref-20 to +60 s, snr_db = its 2 s RMS peak over the median pre-event RMS (event_net.qxn_event).

  ~/miniconda3/envs/surface/bin/python src/trends/gather_amps.py
Out: /data/wsd01/ak287/trends/amps.parquet (id, station, amp, snr_db), float32
"""
import os, glob
from multiprocessing import Pool
import numpy as np, pandas as pd

RELABEL = "/data/wsd01/ak287/relabel/days"
OUT = "/data/wsd01/ak287/trends"


def one(d):
    f = os.path.join(d, "qxn.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 50:
        return None
    q = pd.read_csv(f, usecols=["id", "station", "model", "amp", "snr_db"])
    q = q[q.model == "v13"].drop(columns="model")
    return q.astype({"amp": np.float32, "snr_db": np.float32, "station": "category"})


def main():
    days = sorted(glob.glob(os.path.join(RELABEL, "20*")))
    with Pool(16) as p:
        parts = [x for x in p.imap(one, days, chunksize=20) if x is not None]
    A = pd.concat(parts, ignore_index=True)
    A["station"] = A.station.astype("category")
    A.to_parquet(os.path.join(OUT, "amps.parquet"), index=False)
    print(len(A), A.id.nunique())


if __name__ == "__main__":
    main()
