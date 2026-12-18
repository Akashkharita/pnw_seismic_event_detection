"""Validate the final relabelled catalog (final_labels.py: deployed event model + px clean-up, 2010-2025) against every independent list
we have, plus label-free checks. Diagnostic; nothing is retrained.

Matching (one rule for every list): a reference event matches the catalog event whose onset tref is closest to
t0 + tt, inside [t0 + tt + LO, t0 + tt + HI]; tt is the P travel time hypot(dist, 8 km) / 6 km/s for located
earthquakes and explosions and 0 for surface events (their origin time is the onset). LO/HI: -8/+12 s where the
reference time is an analyst origin or pick (the consistent PNSN matching), -60/+120 s where it is a rounded or
approximate start (ESEC, the surface-flow catalogs).

References
  PNSN      live/pnsn.csv: PNSN eq <= 75 km, px 20-100 km, su <= 20 km of the summit (the label-usable set)
  ComCat    USGS FDSN, every event type within 100 km, 2010-2025 (/data/wsd01/ak287/validate/cc_<year>.csv)
  su_picks  PNSN analyst surface-event picks (~/surface_events/data/events/su_picks.txt), first pick per evid
  ESEC      Exotic Seismic Events Catalog entries at Mount Rainier (surfcat data/esec_loc/events.csv)
  flows     surface-flow / avalanche catalogs (~/surface_events/data/events/catalog_*rainier*.csv, catalog_Avalanche_*)
Splits: the event model was trained on PNSN events before 2021, so 2010-2020 is partly in-sample; 2021-2025 is not.
Label-free: local hour, weekday and month by label (explosions are daytime weekday work; surface events follow
the melt season and afternoon warming; earthquakes have no clock).

    ~/miniconda3/envs/surface/bin/python src/retrain/validate_final.py
Out: /data/wsd01/ak287/validate/report.txt, matches_<ref>.csv, summary.json
"""
import os, glob, json
import numpy as np, pandas as pd

OUT = "/data/wsd01/ak287/validate"
LIVE = "/data/wsd01/ak287/live"
SE = os.path.expanduser("~/surface_events/data/events")
ESEC = os.path.expanduser("~/surfcat/data/esec_loc/events.csv")
SUMMIT = (46.85194, -121.76009)
CL = ["eq", "px", "su"]
OTHER = ["noise", "far_eq"]                           # final labels that are not a PNSN class
FINAL = "/data/wsd01/ak287/final/labels.pkl"


def km(la, lo):
    return np.hypot((np.asarray(la, float) - SUMMIT[0]) * 111.2, (np.asarray(lo, float) - SUMMIT[1]) * 111.2 * np.cos(np.radians(SUMMIT[0])))


def utc(s, **kw):
    return pd.to_datetime(s, utc=True, **kw)


def catalog():
    l = pd.read_pickle(FINAL)                          # final_labels.py: model labels with the px clean-up
    l = l[l.id.notna()].copy()
    l["t"] = utc(l.tref, format="ISO8601")
    return l.sort_values("t").reset_index(drop=True)


def match(C, R, lo, hi):
    """R: t0 (UTC), tt (s). Adds cat_id, label, p_*, n_sta, dt (catalog onset - expected), or NaN when unmatched."""
    tc = C.t.astype("int64").to_numpy() / 1e9
    exp = R.t0.astype("int64").to_numpy() / 1e9 + R.tt.to_numpy()
    i0, i1 = np.searchsorted(tc, exp + lo), np.searchsorted(tc, exp + hi, side="right")
    best = np.full(len(R), -1)
    for k in range(len(R)):
        if i1[k] > i0[k]:
            best[k] = i0[k] + int(np.argmin(np.abs(tc[i0[k]:i1[k]] - exp[k])))
    ok = best >= 0
    R = R.copy()
    for c in ["id", "label", "p_eq", "p_px", "p_su", "conf", "n_sta", "n_snr10", "top_d_summit"]:
        R[("cat_id" if c == "id" else c)] = np.where(ok, C[c].to_numpy()[np.maximum(best, 0)], None if c in ("id", "label") else np.nan)
    R["dt"] = np.where(ok, tc[np.maximum(best, 0)] - exp, np.nan)
    return R


def table(R, truth="cls"):
    m = R[R.label.notna()]
    rec = R.groupby(truth).apply(lambda g: pd.Series(dict(n=len(g), matched=g.label.notna().mean(),
                                                       **{f"as_{c}": (g.label == c).sum() / max(g.label.notna().sum(), 1) for c in CL + OTHER})),
                                 include_groups=False)
    return rec.round(3), m


def f1(y, p):
    return float(np.mean([2 * ((p == c) & (y == c)).sum() / max((p == c).sum() + (y == c).sum(), 1) for c in CL if (y == c).any()]))


def pnsn(C, L, S):
    P = pd.read_csv(os.path.join(LIVE, "pnsn.csv"))
    R = P.assign(t0=utc(P.t, format="ISO8601"), cls=P.etype,
                 tt=np.where(P.etype == "su", 0, np.hypot(P.dist.fillna(0), 8) / 6.0))
    R = match(C, R, -8, 12)
    R["year"] = R.t0.dt.year
    R.to_csv(os.path.join(OUT, "matches_pnsn.csv"), index=False)
    L.append("== PNSN (label-usable set: eq <= 75 km, px 20-100 km, su <= 20 km), match -8..+12 s of t0 + P time")
    for name, g in [("2010-2020 (partly in training)", R[R.year <= 2020]), ("2021-2025 (out of sample)", R[(R.year >= 2021) & (R.year <= 2025)])]:
        rec, m = table(g)
        L.append(f"\n{name}: {len(g)} PNSN events, matched {g.label.notna().mean():.3f}; macro F1 on matched {f1(m.cls.to_numpy(), m.label.to_numpy()):.3f}")
        L.append(rec.to_string())
        S[f"pnsn_{name[:9]}"] = dict(n=len(g), matched=float(g.label.notna().mean()), f1=f1(m.cls.to_numpy(), m.label.to_numpy()),
                                     table=rec.reset_index().to_dict("records"))
    o = R[(R.year >= 2021) & (R.year <= 2025) & R.label.notna()]
    L.append("\n2021-2025 by distance from the summit (matched events; share labelled eq / px / su):")
    b = pd.cut(o.dist, [-1, 5, 10, 20, 40, 75, 100], labels=["0-5", "5-10", "10-20", "20-40", "40-75", "75-100"])
    L.append(o.groupby(["cls", b], observed=True).apply(lambda g: pd.Series(dict(n=len(g), **{c: (g.label == c).mean() for c in CL})),
                                                        include_groups=False).round(3).to_string())
    L.append("\n2021-2025 by catalog confidence (max class probability; matched events):")
    cb = pd.cut(o.conf, [0, .6, .8, .9, .99, 1.001], labels=["<0.6", "0.6-0.8", "0.8-0.9", "0.9-0.99", ">=0.99"])
    L.append(o.groupby(cb, observed=True).apply(lambda g: pd.Series(dict(n=len(g), correct=(g.label == g.cls).mean())), include_groups=False).round(3).to_string())
    L.append("\nby year (matched share / correct share of matched):")
    L.append(R[R.year <= 2025].groupby(["year", "cls"]).apply(lambda g: f"{g.label.notna().mean():.2f}/{(g.label == g.name[1]).sum() / max(g.label.notna().sum(), 1):.2f}",
                                                             include_groups=False).unstack().to_string())
    return R


def comcat(C, L, S):
    A = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(os.path.join(OUT, "cc_20*.csv")))], ignore_index=True)
    A["dist"] = km(A.latitude, A.longitude)
    A["cls"] = A.type.map({"earthquake": "eq", "explosion": "px", "quarry blast": "px"}).fillna(A.type)
    R = A.assign(t0=utc(A.time, format="ISO8601"), tt=np.hypot(A.dist, 8) / 6.0)
    R = match(C, R, -8, 12)
    R.to_csv(os.path.join(OUT, "matches_comcat.csv"), index=False)
    L.append("\n\n== ComCat, every type within 100 km (2010-2025), match -8..+12 s of origin + P time")
    L.append("types: " + R.type.value_counts().to_dict().__repr__())
    for d0, d1 in [(0, 20), (20, 50), (50, 100)]:
        g = R[(R.dist >= d0) & (R.dist < d1)]
        rec, _ = table(g)
        L.append(f"\n{d0}-{d1} km: {len(g)} events\n" + rec.to_string())
    pn = set(pd.read_csv(os.path.join(LIVE, "pnsn.csv")).evid)
    L.append(f"\nComCat events also in the PNSN label-usable set: {R.id.isin(pn).mean():.2f} (the rest are eq > 75 km or px < 20 km)")
    S["comcat"] = dict(n=len(R), matched=float(R.label.notna().mean()), table=table(R)[0].reset_index().to_dict("records"))
    return R


def su_picks(C, L, S):
    s = pd.read_csv(os.path.join(SE, "su_picks.txt"), sep="|", skipinitialspace=True)
    s.columns = [c.strip() for c in s.columns]
    s["t"] = utc(s.date.str.strip(), format="%Y/%m/%d %H:%M:%S")
    g = s[s.t >= "2010-01-01"].groupby("evid").agg(t0=("t", "min"), n_picks=("sta", "size")).reset_index()
    R = match(C, g.assign(tt=0.0, cls="su"), -8, 12)
    R.to_csv(os.path.join(OUT, "matches_su_picks.csv"), index=False)
    m = R[R.label.notna()]
    L.append(f"\n\n== PNSN analyst su picks (first pick per evid), 2010-{R.t0.max().year}: {len(R)} su, matched {R.label.notna().mean():.3f}; "
             f"labelled su {(m.label == 'su').mean():.3f}, px {(m.label == 'px').mean():.3f}, eq {(m.label == 'eq').mean():.3f}")
    L.append("by number of analyst picks: " + R.groupby(pd.cut(R.n_picks, [0, 2, 4, 7, 99])).apply(
        lambda x: f"n {len(x)} matched {x.label.notna().mean():.2f} su {(x.label == 'su').sum() / max(x.label.notna().sum(), 1):.2f}", include_groups=False).to_string())
    S["su_picks"] = dict(n=len(R), matched=float(R.label.notna().mean()), su=float((m.label == "su").mean()))
    return R


def esec(C, L, S):
    E = pd.read_csv(ESEC)
    E = E[E.name.str.contains("Rainier", na=False)].copy()
    E["t0"] = utc(E.starttime, format="%Y_%m_%d %H%M%S")
    E = E[E.t0 >= "2010-01-01"]
    R = match(C, E.assign(tt=0.0, cls="su"), -60, 120)
    R.to_csv(os.path.join(OUT, "matches_esec.csv"), index=False)
    L.append(f"\n\n== ESEC at Mount Rainier since 2010 ({len(R)} events), match -60..+120 s of the start time")
    L.append(R[["t0", "name", "type", "label", "p_su", "n_sta", "dt"]].to_string(index=False))
    S["esec"] = dict(n=len(R), matched=int(R.label.notna().sum()), su=int((R.label == "su").sum()))
    return R


def flows(C, L, S):
    fs = sorted(glob.glob(os.path.join(SE, "catalog_all_rainier*.csv")) + glob.glob(os.path.join(SE, "catalog_Avalanche_*.csv")))
    A = pd.concat([pd.read_csv(f, usecols=["otime"]).assign(src=os.path.basename(f)) for f in fs])
    A["t0"] = utc(A.otime, format="ISO8601")
    A = A.drop_duplicates("t0").sort_values("t0")
    R = match(C, A.assign(tt=0.0, cls="su"), -60, 120)
    R.to_csv(os.path.join(OUT, "matches_flows.csv"), index=False)
    m = R[R.label.notna()]
    L.append(f"\n\n== surface-flow / avalanche catalogs ({len(R)} unique start times, {R.t0.min().date()} - {R.t0.max().date()}), match -60..+120 s")
    L.append(f"matched {R.label.notna().mean():.3f}; labelled su {(m.label == 'su').mean():.3f}, px {(m.label == 'px').mean():.3f}, eq {(m.label == 'eq').mean():.3f}")
    S["flows"] = dict(n=len(R), matched=float(R.label.notna().mean()), su=float((m.label == "su").mean()))
    return R


def clocks(C, L, S):
    C = C[C.t < "2026-01-01"]
    L.append("\n\n== label-free checks (2010-2025, all catalog events)")
    L.append(f"labels: {C.label.value_counts().to_dict()}")
    day = C.local_hour.between(8, 16)
    wk = C.weekday < 5
    t = C.groupby("label").apply(lambda g: pd.Series(dict(n=len(g), daytime_8_17=day[g.index].mean(), weekday=wk[g.index].mean(),
                                                         work_hours=(day & wk)[g.index].mean(), jun_sep=g.t.dt.month.between(6, 9).mean())),
                                 include_groups=False)
    L.append("share of events (expected with no clock: daytime 0.375, weekday 0.714, work hours 0.268, Jun-Sep 0.334):\n" + t.round(3).to_string())
    h = C.groupby(["label", "local_hour"]).size().unstack(0).fillna(0)
    L.append("\nlocal hour, share per label:\n" + (h / h.sum()).round(3).T.to_string())
    mo = C.groupby(["label", C.t.dt.month]).size().unstack(0).fillna(0)
    L.append("\nmonth, share per label:\n" + (mo / mo.sum()).round(3).T.to_string())
    S["clocks"] = t.reset_index().to_dict("records")


def main():
    os.makedirs(OUT, exist_ok=True)
    C = catalog()
    L, S = [f"catalog: {len(C):,} events, {C.t.min()} - {C.t.max()}"], {}
    pnsn(C, L, S); comcat(C, L, S); su_picks(C, L, S); esec(C, L, S); flows(C, L, S); clocks(C, L, S)
    out = "\n".join(L)
    open(os.path.join(OUT, "report.txt"), "w").write(out + "\n")
    json.dump(S, open(os.path.join(OUT, "summary.json"), "w"), default=str, indent=1)
    print(out)


if __name__ == "__main__":
    main()
