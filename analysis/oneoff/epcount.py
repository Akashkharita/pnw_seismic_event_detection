import os, sys, glob
import numpy as np, pandas as pd
from obspy import read_inventory
sys.path.insert(0, "src/source"); os.environ["PS_OUT"] = "/data/wsd01/ak287/source/resp"
import path_site as P
E = P.eq_rows(); E = E[E.snr_db >= P.SNR_MIN]; E["t"] = pd.to_datetime(E.t0.str[:10])
A = P.load(); su = A[(A.label == "su") & (A.snr_db >= P.SNR_MIN)].copy(); su["t"] = pd.to_datetime(su.t0.str[:10])
print("data span", su.t.min(), su.t.max(), E.t.min(), E.t.max())
for f in sorted(glob.glob(P.RESP_DIR + "/resp_*.xml")):
    ns = f.split("resp_")[1][:-4]; rows = []
    for c in [c for n in read_inventory(f) for s in n for c in s if c.code[-1] == "Z"]:
        rows.append((pd.Timestamp(str(c.start_date)[:10]), (c.sensor.description or "")[:40], round(c.response.instrument_sensitivity.value, -3)))
    rows = sorted(set(rows)); ch = []; prev = None
    for t, d, s in rows:
        if prev is not None and (d, s) != prev: ch.append(t)
        prev = (d, s)
    ch = sorted({c for c in ch if su.t.min() < c < su.t.max()})
    e, s_ = E[(E.station == ns) & (E.band == "2-4")], su[(su.station == ns) & (su.band == "2-4")]
    cuts = [pd.Timestamp("1900-01-01")] + ch + [pd.Timestamp("2100-01-01")]
    print(ns, [(str(a.date()), int(((e.t >= a) & (e.t < b)).sum()), int(((s_.t >= a) & (s_.t < b)).sum())) for a, b in zip(cuts[:-1], cuts[1:])])
