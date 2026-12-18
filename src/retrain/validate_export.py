"""Tables for the validation dashboard, from validate_final.py's matches and the final labels.

    OMP_NUM_THREADS=4 ~/miniconda3/envs/surface/bin/python src/retrain/validate_export.py
Out: /data/wsd01/ak287/validate/dash/*.csv
"""
import os
import numpy as np, pandas as pd

V = "/data/wsd01/ak287/validate"
OUT = os.path.join(V, "dash")
LAB = ["eq", "px", "su", "noise", "far_eq"]


def shares(g):
    m = g[g.label.notna()]
    return pd.Series(dict(n=len(g), matched=round(g.label.notna().mean(), 4),
                          **{c: round((m.label == c).mean(), 4) if len(m) else np.nan for c in LAB}))


def main():
    os.makedirs(OUT, exist_ok=True)
    P = pd.read_csv(os.path.join(V, "matches_pnsn.csv"))
    P = P[P.year <= 2025]
    P["period"] = np.where(P.year >= 2021, "2021-2025", "2010-2020")
    P.groupby(["period", "cls"]).apply(shares, include_groups=False).reset_index().to_csv(f"{OUT}/pnsn_class.csv", index=False)
    o = P[P.period == "2021-2025"].copy()
    o["dist_km"] = pd.cut(o.dist, [-1, 5, 10, 20, 40, 75, 100], labels=["0-5", "5-10", "10-20", "20-40", "40-75", "75-100"]).astype(str)
    d = o[o.label.notna()].groupby(["cls", "dist_km"]).apply(shares, include_groups=False).reset_index()
    d[d.n >= 20].drop(columns="matched").to_csv(f"{OUT}/pnsn_dist.csv", index=False)
    m = o[o.label.notna()].copy()
    m["conf_bin"] = pd.cut(m.conf, [0, .6, .8, .9, .99, 1.001], labels=["<0.6", "0.6-0.8", "0.8-0.9", "0.9-0.99", ">=0.99"]).astype(str)
    m.groupby("conf_bin").apply(lambda g: pd.Series(dict(n=len(g), correct=round((g.label == g.cls).mean(), 4))), include_groups=False
                               ).reset_index().to_csv(f"{OUT}/pnsn_conf.csv", index=False)
    P.groupby(["year", "cls"]).apply(lambda g: pd.Series(dict(n=len(g), matched=round(g.label.notna().mean(), 4),
                                                             correct=round((g.label == g.name[1]).sum() / max(g.label.notna().sum(), 1), 4))),
                                     include_groups=False).reset_index().to_csv(f"{OUT}/pnsn_year.csv", index=False)
    e = o[o.cls == "eq"]
    r = []
    for dim, b in [("distance_km", pd.cut(e.dist, [0, 5, 10, 20, 40, 75], labels=["0-5", "5-10", "10-20", "20-40", "40-75"])),
                   ("magnitude", pd.cut(e.mag, [-2, 0, 0.5, 1, 1.5, 9], labels=["<=0", "0-0.5", "0.5-1", "1-1.5", ">1.5"]))]:
        g = e.groupby(b, observed=True).label.agg(lambda x: x.notna().mean())
        n = e.groupby(b, observed=True).size()
        r += [dict(dimension=dim, bin=str(k), n=int(n[k]), matched=round(g[k], 4)) for k in g.index]
    pd.DataFrame(r).to_csv(f"{OUT}/pnsn_eq_found.csv", index=False)

    C = pd.read_csv(os.path.join(V, "matches_comcat.csv"))
    C = C[C.cls.isin(["eq", "px"])]
    C["dist_km"] = pd.cut(C.dist, [0, 20, 50, 100], labels=["0-20", "20-50", "50-100"]).astype(str)
    C.groupby(["dist_km", "cls"]).apply(shares, include_groups=False).reset_index().query("n >= 20").to_csv(f"{OUT}/comcat.csv", index=False)

    E = pd.read_csv(os.path.join(V, "matches_esec.csv"))
    E.assign(date=E.t0.str[:10], label=E.label.fillna("not found"))[["date", "name", "type", "label", "p_su", "n_sta"]].to_csv(f"{OUT}/esec.csv", index=False)
    rows = []
    for ref, f in [("PNSN analyst su picks", "matches_su_picks.csv"), ("Flow and avalanche catalogs", "matches_flows.csv"), ("ESEC, Mount Rainier", "matches_esec.csv")]:
        x = pd.read_csv(os.path.join(V, f)); mm = x[x.label.notna()]
        rows.append(dict(reference=ref, n=len(x), found=int(len(mm)), found_share=round(len(mm) / len(x), 4), su_share=round((mm.label == "su").mean(), 4)))
    pd.DataFrame(rows).to_csv(f"{OUT}/su_refs.csv", index=False)

    L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")
    L["work"] = L.local_hour.between(8, 16) & (L.weekday < 5)
    pn = pd.read_csv("/data/wsd01/ak287/live/pnsn.csv")
    t = pd.to_datetime(pn.t, utc=True, format="ISO8601").dt.tz_convert("America/Los_Angeles")
    pn = pn[t.dt.year <= 2025].assign(local_hour=t.dt.hour, weekday=t.dt.weekday)
    pn["work"] = pn.local_hour.between(8, 16) & (pn.weekday < 5)
    pn["group"] = "PNSN " + pn.etype
    L["group"] = "catalog " + L.label
    A = pd.concat([L[["group", "local_hour", "weekday", "work"]], pn[["group", "local_hour", "weekday", "work"]]])
    A.groupby("group").agg(n=("work", "size"), work_hours=("work", "mean"), weekend=("weekday", lambda w: (w >= 5).mean()),
                           night=("local_hour", lambda h: ((h >= 20) | (h <= 5)).mean())).round(4).reset_index().to_csv(f"{OUT}/clocks.csv", index=False)
    h = A.groupby(["group", "local_hour"]).size().rename("k").reset_index()
    h["share"] = (h.k / h.groupby("group").k.transform("sum")).round(4)
    h[h.group.isin(["catalog px", "catalog noise", "PNSN px", "catalog su", "catalog eq"])][["group", "local_hour", "share"]].to_csv(f"{OUT}/hours.csv", index=False)

    X = pd.read_csv("/data/wsd01/ak287/px_fix/px_scores.csv").merge(L[["id", "local_hour", "weekday"]], on="id")
    day = X.local_hour.between(8, 16); wk = X.weekday >= 5
    D = X[day & ~X.pnsn & ~X.far]
    pnsn = X[X.pnsn]
    pd.DataFrame([dict(cut=c, kept=int((D.p_blast >= c).sum()), weekend_share=round(wk[D.index][D.p_blast >= c].mean(), 4),
                       pnsn_px_kept=round((pnsn.p_blast >= c).mean(), 4)) for c in [0, .3, .5, .7, .9, .97]]).to_csv(f"{OUT}/px_cut.csv", index=False)
    L.label.value_counts().rename_axis("label").reset_index(name="n").to_csv(f"{OUT}/final_counts.csv", index=False)
    print(sorted(os.listdir(OUT)))


if __name__ == "__main__":
    main()
