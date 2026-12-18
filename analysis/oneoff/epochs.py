import os, sys, json, glob
import numpy as np, pandas as pd
from obspy import read_inventory
sys.path.insert(0, "src/source"); os.environ["PS_OUT"] = "/data/wsd01/ak287/source/resp"; os.environ["PS_RESP"] = "1"
import path_site as P
W = "/data/wsd01/ak287/source/resp"
ep = {}
for f in sorted(glob.glob(W + "/resp_*.xml")):
    ns = f.split("resp_")[1][:-4]; inv = read_inventory(f); rows = []
    for n in inv:
        for s in n:
            for c in s:
                if c.code[-1] != "Z": continue
                d = (c.sensor.description or c.sensor.model or "?") if c.sensor else "?"
                rows.append((str(c.start_date)[:10], c.code, d[:40], round(c.response.instrument_sensitivity.value)))
    rows = sorted(set(rows)); ep[ns] = rows
    print(ns); [print("   ", r) for r in rows]
A = P.load(); su = A[(A.label == "su") & (A.loc_basis == "catalog") & (A.snr_db >= P.SNR_MIN)]
m = json.load(open(W + "/model2.json")); G = json.load(open(W + "/eq_site.json"))["site"]
S = pd.read_parquet(W + "/source_spectra.parquet")
out = []
for b in ["1-2", "2-4", "4-8", "8-16"]:
    D = su[su.band == b].copy(); D["S"] = D.id.map(S[b]); D = D.dropna(subset=["S"])
    D["r"] = np.log10(D.amp) - D.station.map(G[b]) - D.S + 0.5 * np.log10(D.R) + m["model"][b]["K"] * D.R
    D["t"] = pd.to_datetime(D.t0.str[:10])
    for ns, rows in ep.items():
        d = D[D.station == ns]
        dates = sorted({pd.Timestamp(r[0]) for r in rows if (r[2], r[3]) != (rows[0][2], rows[0][3]) or True})
        # sensor-change dates = when (sensor, sensitivity) changes
        ch = []; prev = None
        for r in rows:
            k = (r[2], r[3])
            if prev is not None and k != prev: ch.append(pd.Timestamp(r[0]))
            prev = k
        for c in sorted(set(ch)):
            a, z = d[d.t < c].r, d[d.t >= c].r
            if len(a) > 50 and len(z) > 50:
                out.append(dict(sta=ns, band=b, change=str(c.date()), before=round(a.median(), 2), after=round(z.median(), 2), step=round(z.median() - a.median(), 2), n=(len(a), len(z))))
O = pd.DataFrame(out); print(O.pivot_table(index=["sta", "change"], columns="band", values="step").round(2).to_string())
print(sorted(set(su.station)))
