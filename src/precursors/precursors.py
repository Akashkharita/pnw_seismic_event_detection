"""Precursors of big surface events at Mount Rainier: are small events more frequent in the hours to weeks before a
debris flow, rock / ice fall or avalanche, near its source, than usual?

Steps
  table    one compact row per catalog event: id, time, final label, size S, location (onset_median, else a4; the
           full-network locations of src/locate). -> EV
  targets  the big events: (a) ESEC Rainier events (Allstadt et al. 2017, updated; validate/matches_esec.csv), (b) the
           Rainier surface-flow log (data/precursors/rainier_flow_log.csv, from surfaceFlows_cloud.xlsx; helicopters,
           blasts, moving sources and non-volcanic entries dropped), (c) our largest su: top N_BIG by S within R_BIG km
           of the summit, at least 3 days apart. Each target is tied to its catalog event (nearest in time, within
           MATCH_S s, the largest such) for its time and location. -> data/precursors/targets.csv
  stack    for every target: counts of catalog su in time bins before and after t0, in two areas: the whole mountain
           (< 15 km) and near the source (< R_NEAR km of the target location, if located). Precursor ratio = rate in
           a window before t0 (1 h, 6 h, 24 h, 7 d) / background rate (days -31 to -1 before t0, the same stations
           and season). Stacked over targets (sum of counts / sum of expected), and compared with the same numbers at
           N_NULL random times (same calendar months and years as the targets, no target within 3 days): percentile.
           -> data/precursors/stack.json, per_event.csv

  ~/miniconda3/envs/surface/bin/python src/precursors/precursors.py table|targets|stack
"""
import os, sys, glob, json, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
OUT = os.path.join(REPO, "data", "precursors")
W = "/data/wsd01/ak287/precursors"
EV = os.path.join(W, "events.parquet")
LOC = "/data/wsd01/ak287/locate/days"
SUMMIT = (46.85194, -121.76009)
N_BIG, R_BIG, MATCH_S = 150, 12.0, 120
R_NEAR, R_MTN = 3.0, 15.0
N_NULL = 2000
WINDOWS = {"1 h": 1 / 24, "6 h": 0.25, "24 h": 1.0, "7 d": 7.0}
BG = (-31.0, -1.0)
GAP = 120 / 86400                       # before-windows end 2 min before t0, so the big event itself is not counted
RNG = np.random.default_rng(0)


def km(lat, lon, la0=SUMMIT[0], lo0=SUMMIT[1]):
    return np.hypot((np.asarray(lon) - lo0) * 111.32 * np.cos(np.radians(la0)), (np.asarray(lat) - la0) * 110.57)


def one_loc(d):
    f = os.path.join(LOC, d, "locations.csv")
    if not os.path.exists(f) or os.path.getsize(f) < 10:
        return None
    x = pd.read_csv(f, usecols=lambda c: c in ("id", "onset_median_lat", "onset_median_lon", "a4_lat", "a4_lon"))
    for c in ("onset_median_lat", "onset_median_lon", "a4_lat", "a4_lon"):
        if c not in x:
            x[c] = np.nan
    om = x.onset_median_lat.notna()
    return pd.DataFrame(dict(id=x.id, lat=np.where(om, x.onset_median_lat, x.a4_lat), lon=np.where(om, x.onset_median_lon, x.a4_lon),
                             loc_src=np.where(om, "onset_median", np.where(x.a4_lat.notna(), "a4", ""))))


def table():
    os.makedirs(W, exist_ok=True)
    L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "tref", "label"]]
    L["t"] = pd.to_datetime(L.tref, utc=True, format="ISO8601") + pd.Timedelta(seconds=25)      # tref = catalog t - 25 s
    S = pd.read_parquet("/data/wsd01/ak287/trends/sizes.parquet", columns=["id", "S"])
    with Pool(16) as p:
        G = pd.concat([x for x in p.imap(one_loc, sorted(os.listdir(LOC)), chunksize=20) if x is not None], ignore_index=True)
    E = L.drop(columns="tref").merge(S, on="id", how="left").merge(G.drop_duplicates("id"), on="id", how="left")
    E["r_km"] = km(E.lat, E.lon)
    E.sort_values("t").reset_index(drop=True).to_parquet(EV, index=False)
    print(f"{len(E)} events, located {E.lat.notna().mean():.0%}, with S {E.S.notna().mean():.0%}")


DROP = ("helicopter", "blast", "moving source", "not a volcanic", "plane")


def kind(text):
    t = str(text).lower()
    for k, keys in [("debris flow", ("debris flow", "outburst")), ("ice fall", ("icefall", "ice fall", "ice avalanche")),
                    ("rock fall", ("rockfall", "rock fall", "rock and ice")), ("avalanche", ("avalanche", "avlanche", "wet slide"))]:
        if any(s in t for s in keys):
            return k
    return "unknown"


def targets():
    E = pd.read_parquet(EV, columns=["id", "t", "label", "S", "lat", "lon", "r_km"])
    T = []
    es = pd.read_csv("/data/wsd01/ak287/validate/matches_esec.csv")
    for r in es.itertuples():
        T.append(dict(src="ESEC", t0=pd.Timestamp(r.start, tz="UTC"), kind=kind(r.type), note=f"{r.type}; {r.name}",
                      lat0=r.latitude, lon0=r.longitude))
    fl = pd.read_csv(os.path.join(OUT, "rainier_flow_log.csv"))
    for r in fl.itertuples():
        if not isinstance(r.t_start, str) or any(k in str(r.remarks).lower() for k in DROP) or r.t_start < "2010":
            continue
        T.append(dict(src="flow log", t0=pd.Timestamp(r.t_start, tz="UTC"), kind=kind(r.remarks), note=str(r.remarks) if r.remarks == r.remarks else ""))
    T = pd.DataFrame(T)
    # tie to the catalog: the largest catalog event within MATCH_S s
    tt = E.t.astype("int64").to_numpy() / 1e9
    rows = []
    for r in T.itertuples():
        w = 900 if r.kind == "debris flow" else MATCH_S          # debris flows build up slowly: the catalog event can lag
        a, b = np.searchsorted(tt, [r.t0.timestamp() - MATCH_S, r.t0.timestamp() + w])
        c = E.iloc[a:b]
        c = c.loc[[c.S.fillna(-99).idxmax()]] if len(c) else None
        rows.append(dict(r._asdict(), id=c.id.iloc[0] if c is not None else None, t=c.t.iloc[0] if c is not None else r.t0,
                         label=c.label.iloc[0] if c is not None else None, S=c.S.iloc[0] if c is not None else np.nan,
                         lat=c.lat.iloc[0] if c is not None and c.lat.notna().iloc[0] else getattr(r, "lat0", np.nan),
                         lon=c.lon.iloc[0] if c is not None and c.lat.notna().iloc[0] else getattr(r, "lon0", np.nan)))
    T = pd.DataFrame(rows)
    m = T.lat0.notna()                                         # ESEC: the mapped source beats a network location
    T.loc[m, "lat"], T.loc[m, "lon"] = T.lat0[m], T.lon0[m]
    T = T.drop(columns=["Index", "lat0", "lon0"], errors="ignore")
    # one target per real event: ESEC first, then the flow log; drop any target within 30 min of one already kept
    T = T.sort_values(["src", "t0"]).reset_index(drop=True)
    kept = []
    for i, r in T.iterrows():
        if all(abs((r.t0 - T.t0[j]).total_seconds()) > 1800 for j in kept):
            kept.append(i)
    T = T.loc[kept]
    # our largest su near the summit, 3 days apart, not already a target
    big = E[(E.label == "su") & (E.r_km <= R_BIG) & E.S.notna()].sort_values("S", ascending=False)
    taken = list(T.t.astype("int64") / 1e9)
    keep = []
    for r in big.itertuples():
        x = r.t.timestamp()
        if all(abs(x - y) > 3 * 86400 for y in taken):
            keep.append(dict(src="largest su", t0=r.t, kind="large su", note=f"S {r.S:.2f}", id=r.id, t=r.t, label=r.label, S=r.S, lat=r.lat, lon=r.lon))
            taken.append(x)
        if len(keep) >= N_BIG:
            break
    T = pd.concat([T, pd.DataFrame(keep)], ignore_index=True)
    T["r_km"] = km(T.lat, T.lon)
    T.to_csv(os.path.join(OUT, "targets.csv"), index=False)
    print(T.groupby(["src", "kind"]).size().to_string())
    print(f"tied to a catalog event: {T.id.notna().mean():.0%}; located: {T.lat.notna().mean():.0%}")


def counts(tt, mask, t0, edges):
    """Event counts in bins [t0 + edges] (edges in days)."""
    i = np.searchsorted(tt, t0 + edges * 86400)
    c = np.diff(i)
    if mask is not None:
        cm = np.concatenate([[0], np.cumsum(mask)])
        c = np.diff(cm[i])
    return c


def stack():
    E = pd.read_parquet(EV, columns=["t", "label", "lat", "lon", "r_km"])
    E = E[(E.label == "su") & ((E.r_km <= R_MTN) | E.r_km.isna())].reset_index(drop=True)
    tt = E.t.astype("int64").to_numpy() / 1e9
    lat, lon = E.lat.to_numpy(), E.lon.to_numpy()
    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601")
    T = T[T.t >= pd.Timestamp("2010-02-15", tz="UTC")].reset_index(drop=True)
    t0s = T.t.astype("int64").to_numpy() / 1e9

    def ratios(t0, la, lo, near):
        out = {}
        if near:
            if not np.isfinite(la):
                return None
            a, b = np.searchsorted(tt, [t0 + BG[0] * 86400, t0 + 1 * 86400])
            sel = np.zeros(len(tt), bool)
            sel[a:b] = km(lat[a:b], lon[a:b], la, lo) <= R_NEAR
        else:
            sel = None
        bg = counts(tt, sel, t0, np.array(BG))[0]
        bg_rate = bg / (BG[1] - BG[0])
        for k, w in WINDOWS.items():
            n = counts(tt, sel, t0, np.array([-w, -GAP]))[0]
            out[k] = (int(n), float(bg_rate * w))
        return out

    # null times: same calendar month and year as the targets, no target within 3 days, inside the catalog
    tgt_days = set(np.floor(t0s / 86400).astype(int))
    null = []
    months = pd.to_datetime(T.t).dt.to_period("M").astype(str).to_numpy()
    while len(null) < N_NULL:
        m = pd.Period(RNG.choice(months))
        x = (m.start_time.tz_localize("UTC") + pd.Timedelta(seconds=float(RNG.uniform(0, m.days_in_month * 86400)))).timestamp()
        if all(abs(int(x // 86400) - d) > 3 for d in tgt_days):
            null.append(x)
    # isolated targets: no other target in the 7 days before (a series of rockfalls would count each other as precursors)
    iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])
    groups = [("all targets", np.ones(len(T), bool))] + [(k, (T.kind == k).to_numpy()) for k in T.kind.unique()]
    res, per, frac = {}, [], {}
    for area, near in [("mountain", False), ("near source", True)]:
        obs = [ratios(t0, la, lo, near) for t0, la, lo in zip(t0s, T.lat, T.lon)]
        for i, o in enumerate(obs):
            if o:
                per.append(dict(area=area, i=i, isolated=bool(iso[i]), **{f"n_{k}": v[0] for k, v in o.items()},
                                **{f"exp_{k}": round(v[1], 3) for k, v in o.items()},
                                **{f"p_{k}": round(float(stats.poisson.sf(v[0] - 1, max(v[1], 1e-9))), 4) for k, v in o.items()}))
        if near:   # null for near-source: random times at the targets' locations
            idx = RNG.integers(0, len(T), N_NULL)
            nl = [ratios(x, T.lat[j], T.lon[j], True) for x, j in zip(null, idx)]
        else:
            nl = [ratios(x, np.nan, np.nan, False) for x in null]
        nv = {k: np.array([[o[k][0], o[k][1]] for o in nl if o]) for k in WINDOWS}
        res[area], frac[area] = {}, {}
        # share of single events with a significant excess (Poisson p < 0.05), targets vs random times
        frac[area]["random times"] = {k: round(float((stats.poisson.sf(nv[k][:, 0] - 1, np.maximum(nv[k][:, 1], 1e-9)) < 0.05).mean()), 3) for k in WINDOWS}
        for sub, sm in [("all", np.ones(len(T), bool)), ("isolated", iso)]:
            res[area][sub] = {}
            for grp, sel in groups:
                oo = [o for o, s1, s2 in zip(obs, sel, sm) if o and s1 and s2]
                if not oo:
                    continue
                r = res[area][sub][grp] = {"n_targets": len(oo)}
                if sub == "all":
                    frac[area][grp] = {k: round(float(np.mean([stats.poisson.sf(o[k][0] - 1, max(o[k][1], 1e-9)) < 0.05 for o in oo])), 3) for k in WINDOWS}
                for k in WINDOWS:
                    n, e = sum(o[k][0] for o in oo), sum(o[k][1] for o in oo)
                    draws = np.array([nv[k][RNG.integers(0, len(nv[k]), len(oo))].sum(0) for _ in range(2000)])
                    rr = draws[:, 0] / np.maximum(draws[:, 1], 1e-9)
                    ratio = n / e if e > 0 else np.nan
                    r[k] = dict(n=n, expected=round(e, 1), ratio=round(ratio, 2), null_median=round(float(np.median(rr)), 2),
                                null_05=round(float(np.quantile(rr, .05)), 2), null_95=round(float(np.quantile(rr, .95)), 2),
                                pct=round(float((rr < ratio).mean()), 3))
    # stacked time series (hours -72..+24 in 2-h bins, days -30..+7), per group, targets vs random times
    eh, ed = np.arange(-72, 25, 2) / 24, np.arange(-30, 8, 1.0)
    series = {}

    def curve(times, las, los, edges, near):
        acc, nb = np.zeros(len(edges) - 1), 0
        for t0, la, lo in zip(times, las, los):
            if near:
                if not np.isfinite(la):
                    continue
                a, b = np.searchsorted(tt, [t0 + BG[0] * 86400, t0 + edges[-1] * 86400])
                sel = np.zeros(len(tt), bool); sel[a:b] = km(lat[a:b], lon[a:b], la, lo) <= R_NEAR
            else:
                sel = None
            bg = counts(tt, sel, t0, np.array(BG))[0] / (BG[1] - BG[0])
            if bg <= 0:
                continue
            acc += counts(tt, sel, t0, edges) / (np.diff(edges) * bg)
            nb += 1
        return (acc / max(nb, 1)).round(3).tolist(), nb
    j = RNG.integers(0, len(T), 400)
    for area, near in [("mountain", False), ("near source", True)]:
        for scale, edges in [("hours", eh), ("days", ed)]:
            nc, nn = curve(np.array(null[:400]), T.lat.to_numpy()[j], T.lon.to_numpy()[j], edges, near)
            series[f"{area}|{scale}"] = dict(edges=edges.round(4).tolist(), null=nc, n_null=nn, groups={})
            for grp, sel in groups:
                for sub, sm in [("all", np.ones(len(T), bool)), ("isolated", iso)]:
                    k = sel & sm
                    c, n = curve(t0s[k], T.lat[k], T.lon[k], edges, near)
                    series[f"{area}|{scale}"]["groups"][f"{grp}|{sub}"] = dict(curve=c, n=n)
    # single-event timelines near the source for the named events (not 'unknown', not 'large su'): 2-h counts, -7 d .. +1 d
    et = np.arange(-7 * 24, 25, 2) / 24
    tl = []
    for i, r in T.iterrows():
        if r.kind in ("unknown", "large su") or not np.isfinite(r.lat):
            continue
        t0 = t0s[i]
        a, b = np.searchsorted(tt, [t0 + BG[0] * 86400, t0 + et[-1] * 86400])
        sel = np.zeros(len(tt), bool); sel[a:b] = km(lat[a:b], lon[a:b], r.lat, r.lon) <= R_NEAR
        bg = counts(tt, sel, t0, np.array(BG))[0] / (BG[1] - BG[0])
        tl.append(dict(i=int(i), src=r.src, kind=r.kind, t=str(r.t)[:19], note=str(r.note)[:120], S=None if pd.isna(r.S) else round(float(r.S), 2),
                       isolated=bool(iso[i]), lat=round(float(r.lat), 4), lon=round(float(r.lon), 4), bg_per_2h=round(float(bg / 12), 3),
                       counts=counts(tt, sel, t0, et).astype(int).tolist()))
    json.dump(dict(windows=list(WINDOWS), bg=BG, r_near=R_NEAR, n_null=N_NULL, n_isolated=int(iso.sum()), stats=res, frac=frac,
                   series=series, timeline_edges=et.round(4).tolist(), timelines=tl,
                   targets=T.assign(t=T.t.astype(str).str[:19], isolated=iso)[["src", "kind", "t", "S", "lat", "lon", "r_km", "isolated", "note"]]
                   .replace({np.nan: None}).to_dict("records")),
              open(os.path.join(OUT, "stack.json"), "w"), indent=1, default=float)
    P = pd.DataFrame(per)
    P = P.join(T[["src", "kind", "t", "S", "r_km", "note"]], on="i")
    P.to_csv(os.path.join(OUT, "per_event.csv"), index=False)
    for area, g0 in res.items():
      for sub, g in g0.items():
        print(f"\n{area}, {sub} targets: stacked rate before t0 / background (days -31..-1); null median and 95th percentile from random times")
        for grp, v in g.items():
            print(f"  {grp:12s} (n={v['n_targets']:3d}) " + "  ".join(
                f"{k}: x{v[k]['ratio']} (null {v[k]['null_median']}, 95% {v[k]['null_95']}, pct {v[k]['pct']})" for k in WINDOWS))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["table", "targets", "stack"])
    a = ap.parse_args()
    dict(table=table, targets=targets, stack=stack)[a.step]()
