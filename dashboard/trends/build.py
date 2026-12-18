"""Data for the Rainier event trends page (index.html): the detection network over time next to the raw event counts,
and (from src/trends/sizes.py) event sizes, the old-network count and its positive controls.

  ~/miniconda3/envs/surface/bin/python dashboard/trends/build.py   -> data.json, index.html (template.html + data)
Inputs: data/trends/station_days.csv, stations.csv (src/trends/station_history.py); final labels
(/data/wsd01/ak287/final/labels.pkl); detection stations per event (data/catalog_v2/events.csv `stations`).
Fixed-network preview: an event counts when >= K_CORE core sites detected it, on days when every core site is usable;
rate = events per usable day. LON and LO2 share one site (Longmire) and count once.
"""
import os, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
T = os.path.join(REPO, "data", "trends")
CORE = {"UW.RCS": "RCS", "UW.RER": "RER", "UW.FMW": "FMW", "UW.LO2": "LON", "UW.LON": "LON"}   # station -> site
CORE_SITES = ["RCS", "RER", "FMW", "LON"]
K_CORE = 2
CLS = ["su", "eq", "px"]


def main():
    d = pd.read_csv(os.path.join(T, "station_days.csv"), parse_dates=["day"])
    d["ns"] = d.net + "." + d.sta
    S = pd.read_csv(os.path.join(T, "stations.csv"))
    S["ns"] = S.net + "." + S.sta
    months = pd.period_range("2010-01", "2025-12", freq="M")
    u = d[d.usable].assign(m=d.day.dt.to_period("M")).groupby(["ns", "m"]).size().unstack(fill_value=0).reindex(columns=months, fill_value=0)
    share = (u / np.array([m.days_in_month for m in months])).round(2)
    S = S[S.ns.isin(share.index)].sort_values(["first", "d_summit_km"])
    stations = [dict(ns=r.ns, d_km=None if pd.isna(r.d_summit_km) else float(r.d_summit_km), first=str(r["first"])[:10], last=str(r["last"])[:10],
                     share=share.loc[r.ns].tolist()) for _, r in S.iterrows()]
    days = pd.date_range("2010-01-01", "2025-12-31")
    U = d[d.usable].pivot_table(index="day", columns="ns", values="usable", aggfunc="any").reindex(days).fillna(False).astype(bool)
    n_use = U.sum(axis=1)
    site = pd.DataFrame({s: U[[c for c, v in CORE.items() if v == s and c in U]].any(axis=1) for s in CORE_SITES})
    full = site.all(axis=1)

    L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "day", "label", "n_sta"]]
    L["day"] = pd.to_datetime(L.day)
    L = L[L.label.isin(CLS)]
    st = pd.read_csv(os.path.join(REPO, "data", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    L = L.merge(st[["id", "stations"]], on="id", how="left")
    L["n_core"] = L.stations.fillna("").map(lambda s: len({CORE[x] for x in s.split(",") if x in CORE}))
    L["m"] = L.day.dt.to_period("M")
    monthly = L.groupby(["m", "label"]).size().unstack(fill_value=0).reindex(index=months, columns=CLS, fill_value=0)
    Lf = L[(L.n_core >= K_CORE) & L.day.isin(full[full].index)]
    mf = Lf.groupby(["m", "label"]).size().unstack(fill_value=0).reindex(index=months, columns=CLS, fill_value=0)
    full_days_m = full.groupby(full.index.to_period("M")).sum().reindex(months, fill_value=0)
    yrs = list(range(2010, 2026))
    yf = Lf.groupby([Lf.day.dt.year, "label"]).size().unstack(fill_value=0).reindex(index=yrs, columns=CLS, fill_value=0)
    yr_all = L.groupby([L.day.dt.year, "label"]).size().unstack(fill_value=0).reindex(index=yrs, columns=CLS, fill_value=0)
    fdy = full.groupby(full.index.year).sum().reindex(yrs, fill_value=0)
    yearly = [dict(year=y, full_days=int(fdy[y]), n_sta=round(float(n_use[n_use.index.year == y].mean()), 1),
                   **{f"all_{c}": int(yr_all.loc[y, c]) for c in CLS},
                   **{f"core_{c}": int(yf.loc[y, c]) for c in CLS},
                   **{f"core_rate_{c}": (round(yf.loc[y, c] / fdy[y], 2) if fdy[y] >= 30 else None) for c in CLS}) for y in yrs]
    data = dict(months=[str(m) for m in months], stations=stations,
                n_sta_month=n_use.groupby(n_use.index.to_period("M")).mean().reindex(months).round(1).tolist(),
                monthly={c: monthly[c].tolist() for c in CLS}, core_monthly={c: mf[c].tolist() for c in CLS},
                core_full_days=full_days_m.astype(int).tolist(), core_sites=CORE_SITES, k_core=K_CORE, yearly=yearly,
                site_cover={s: site[s].groupby(site.index.year).mean().round(2).tolist() for s in CORE_SITES})
    data["sizes"] = json.load(open(os.path.join(T, "sizes_summary.json")))      # src/trends/sizes.py
    data["old"] = json.load(open(os.path.join(T, "old_trend.json")))            # src/trends/old_trend.py (step 3)
    data["old"]["yrs"] = yrs
    data["mag"] = json.load(open(os.path.join(T, "magnitude.json")))     # src/trends/magnitude_explain.py
    data["pair"] = json.load(open(os.path.join(T, "pair_trend.json")))    # src/trends/pair_trend.py (step 4)
    data["sens"] = json.load(open(os.path.join(T, "sensitivity.json")))   # src/trends/sensitivity.py
    data["budget"] = json.load(open(os.path.join(T, "su_budget.json")))     # src/trends/su_budget.py (C55)
    data["subsets"] = json.load(open(os.path.join(T, "su_subsets.json")))   # src/trends/su_subsets.py (C56)
    data["locstab"] = json.load(open(os.path.join(T, "loc_stability.json")))  # src/trends/loc_stability.py (C57)
    js = json.dumps(data, default=lambda o: None if o != o else o)
    open(os.path.join(HERE, "data.json"), "w").write(js)
    open(os.path.join(HERE, "index.html"), "w").write(open(os.path.join(HERE, "template.html")).read().replace("/*DATA*/null", js))
    print(pd.DataFrame(yearly).to_string(index=False))


if __name__ == "__main__":
    main()
