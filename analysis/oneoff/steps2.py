import os, sys, json
import numpy as np, pandas as pd
W = sys.argv[1]; os.environ["PS_OUT"] = W
sys.path.insert(0, "src/source"); import path_site as P
A = P.load(); su = A[(A.label == "su") & (A.loc_basis == "catalog") & (A.snr_db >= P.SNR_MIN)].copy()
m = json.load(open(W + "/model2.json")); G = json.load(open(W + "/eq_site.json"))["site"]
S = pd.read_parquet(W + "/source_spectra.parquet"); su["d"] = pd.to_datetime(su.t0.str[:10])
CH = {"CC.OBSR": ["2016-09-13", "2024-07-24"], "CC.PANH": ["2018-09-13"], "UW.FMW": ["2014-10-13", "2018-10-12"], "UW.LON": ["2014-08-07", "2016-09-23", "2019-06-19"],
      "UW.RCM": ["2014-08-19", "2018-09-19"], "UW.RER": ["2012-09-06", "2012-12-10", "2022-09-20"], "UW.STAR": ["2014-10-13"], "CC.PARA": ["2023-04-24"], "CC.COPP": ["2023-04-24"], "CC.MILD": ["2023-04-24"]}
out = []
for b in ["1-2", "2-4", "4-8", "8-16"]:
    D = su[su.band == b].copy(); D["S"] = D.id.map(S[b]); D = D.dropna(subset=["S"])
    D["r"] = np.log10(D.amp) - D.station.map(G[b]) - D.S + 0.5 * np.log10(D.R) + m["model"][b]["K"] * D.R
    for ns, cs in CH.items():
        d = D[D.sta == ns]
        for c in cs:
            a, z = d[d.d < c].r, d[d.d >= c].r
            if len(a) > 50 and len(z) > 50:
                out.append(dict(sta=ns, change=c, band=b, step=z.median() - a.median()))
print(pd.DataFrame(out).pivot_table(index=["sta", "change"], columns="band", values="step").round(2).to_string())
