import pandas as pd
S = pd.read_csv("/data/wsd01/ak287/helicorder_sel/split/split.csv"); E = pd.read_csv("/data/wsd01/ak287/helicorder_sel/catalog/events.csv").set_index("event_id")
d = S[S.k == 0]; print("dominant n_core quantiles", d.n_core.quantile([.25, .5, .75, .9]).tolist(), "| groups split:", (d.n_sub >= 2).sum(), "of", len(d))
for eid, v in [(1782, "sure"), (2085, "sure"), (1167, "sure"), (576, "sure"), (1735, "DOUBLE"), (1199, "DOUBLE"), (2008, "?double"), (1933, "?"), (2567, "?"), (665, "?"), (1074, "?"), (2940, "?"), (2984, "Wes su"), (1598, "Wes lf"), (1902, "Wes rs"), (2997, "Wes eq")]:
    t0 = pd.Timestamp(E.loc[eid, "t_first"]).timestamp(); s = S[S.event_id == eid]
    print(f"#{eid} [{v}] m{E.loc[eid,'n_sta']}: " + " | ".join(f"k{r.k} {r.onset - t0:+.0f}s n={r.n_core} {r.stations.replace('CC.','').replace('UW.','')}" for r in s.itertuples()))
