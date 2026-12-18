import pandas as pd, numpy as np
L = pd.read_csv("/data/wsd01/ak287/relabel_v3/labels.csv")
T = pd.read_csv("/data/wsd01/ak287/catalog_v3/events_tiers.csv", usecols=["event_id","onset","tier","year","core8_healthy","n_sta"])
E = T.merge(L[["event_id","label","p_su","p_eq","p_px"]], on="event_id", how="left")
print("unlabelled:", E.label.isna().sum())
c = pd.crosstab(E.tier, E.label, margins=True); print(c.to_string())
print((pd.crosstab(E.tier, E.label, normalize="index")*100).round(1).to_string())
# match to v2 final by onset (nearest within 20 s)
F = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id","t_onset","label"])
F["onset"] = pd.to_datetime(F.t_onset).astype("int64")/1e9
F = F.sort_values("onset"); E = E.sort_values("onset")
m = pd.merge_asof(E, F[["onset","label","id"]].rename(columns={"label":"v2"}), on="onset", direction="nearest", tolerance=20)
print("\nmatched to a v2 event within 20 s:", m.v2.notna().mean().round(3), "by tier:", m.groupby("tier").v2.apply(lambda s: s.notna().mean().round(3)).to_dict())
mm = m[m.v2.notna()]
for t in ["A","B","C"]:
    x = mm[mm.tier==t]; print(f"\ntier {t}: agree {(x.label==x.v2).mean():.3f}  (n={len(x)})"); print(pd.crosstab(x.v2, x.label, rownames=["v2"], colnames=["v3"]).to_string())
y = E[(E.tier=="A") & E.core8_healthy]
H = pd.read_csv("/data/wsd01/ak287/catalog_v3/core8_health.csv", parse_dates=["day"]); hd = H[H.core8_healthy].groupby(H.day.dt.year).size()
Y = pd.crosstab(y.year, y.label).div(hd, axis=0).round(2); Y["healthy_days"] = hd
print("\ntier A per healthy day, by label:"); print(Y.to_string())
