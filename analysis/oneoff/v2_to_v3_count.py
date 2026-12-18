import pandas as pd
S16 = set("UW.STAR UW.RCM UW.RCS CC.OBSR UW.RER CC.PANH UW.LON UW.FMW CC.MILD CC.PARA CC.COPP CC.PR05 CC.RUSH CC.PR04 CC.OPCH CC.LONR".split())
F = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["stations","n_sta","label"])
n16 = F.stations.fillna("").str.split(",").map(lambda s: len(S16.intersection(s)))
print("v2 total", len(F))
print("v2 events with >=3 of the 16 stations:", (n16>=3).sum(), " <3:", (n16<3).sum())
print((n16).clip(upper=6).value_counts().sort_index().to_dict())
print("v2 n_sta>=3", (F.n_sta>=3).sum())
