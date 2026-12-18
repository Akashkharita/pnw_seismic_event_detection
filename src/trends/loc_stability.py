"""Is the side pattern of C56 (more su S / summit, fewer N / W / far) real, or do the fixed-network locations drift?
PNSN su have no real locations (~40% sit on five placeholder points), so two other checks:

  A. PNSN earthquakes within R_PNSN km of the summit (analyst locations) located by the same method: per year the
     error, the mean east / north offset and the share put in the same side. A drift here is a drift of the method.
  B. A constant station set: the 2010 stations usable in nearly every year, CORE (STAR, RVC, PANH, LON dropped: STAR
     is down most days of 2018-19, 2022 and 2024, RVC is gone after 2021). Every cleaned su (su_subsets.cleaned) and
     every PNSN eq of A relocated with CORE only (fixed_loc.one_day), and the su side trend counted on days with all
     CORE stations usable, so every counted event had the same stations.
  Plus: the existing fixed locations split by whether STAR was usable that day (same years), to see what STAR does.

  ~/miniconda3/envs/surface/bin/python src/trends/loc_stability.py relocate --procs 12
  ~/miniconda3/envs/surface/bin/python src/trends/loc_stability.py report
Out: /data/wsd01/ak287/trends/core_loc/<day>.csv, all.csv; data/trends/loc_stability.txt / .json
"""
import os, sys, glob, json, argparse
from functools import partial
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import fixed_loc as FL
from old_trend import TR, factor
from sectors import sector, SECTORS, SUMMIT
from su_subsets import cleaned

CORE = {"CC.OBSR", "UW.RCS", "UW.FMW", "UW.RCM", "UW.LO2", "UW.RER"}
OUT = "/data/wsd01/ak287/trends/core_loc"
R_PNSN = 15.0
SIDES = [s[0] for s in SECTORS] + ["summit", "far"]


def pnsn_eq():
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    p = p[(p.etype == "eq") & p.cat_id.notna() & p.lat.notna()].rename(columns={"cat_id": "id", "lat": "plat", "lon": "plon"})
    p["psector"], p["pr"] = sector(p.plat, p.plon)
    p = p[p.pr <= R_PNSN].copy()
    p["d"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.strftime("%Y-%m-%d")
    return p[["id", "d", "year", "plat", "plon", "psector", "pr"]]


def usable():
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"))
    sd["s"] = sd.net + "." + sd.sta
    return sd.pivot_table(index="day", columns="s", values="usable", aggfunc="max").fillna(False).astype(bool)


def relocate(procs):
    os.makedirs(OUT, exist_ok=True)
    S, _, _ = cleaned()
    P = pnsn_eq()
    keep = set(S.id) | set(P.id)
    days = sorted(set(S.d) | set(P.d))
    dirs = [os.path.join(FL.LOC, d) for d in days if os.path.exists(os.path.join(FL.LOC, d, "DONE"))]
    print(f"su {len(S)}, PNSN eq {len(P)}, days {len(dirs)}", flush=True)
    with Pool(procs, FL.init, (keep,)) as p:
        for i, r in enumerate(p.imap_unordered(partial(FL.one_day, stations=CORE, out_dir=OUT), dirs)):
            if r and i % 200 == 0:
                print(i, r, flush=True)
    fs = sorted(glob.glob(os.path.join(OUT, "????-??-??.csv")))
    pd.concat([pd.read_csv(f) for f in fs if os.path.getsize(f) > 4]).to_csv(os.path.join(OUT, "all.csv"), index=False)
    print("CORE_DONE", flush=True)


def offsets(lat, lon, plat, plon):
    de = (lon - plon) * 111.32 * np.cos(np.radians(SUMMIT[0]))
    dn = (lat - plat) * 110.57
    return de, dn


def rates(s, d, min_days=30):
    nd = d.groupby("year").size()
    r = {int(y): float((s.year == y).sum() / nd[y]) for y in nd.index if nd[y] >= min_days}
    return {y: v for y, v in r.items() if v > 0}


def trend_line(name, s, d, min_days=30):
    r = rates(s, d, min_days)
    f = factor(r)
    m = lambda a, b: np.mean([r[y] for y in range(a, b + 1) if y in r] or [np.nan])
    sig = " *" if f and (f["hi"] < 1 or f["lo"] > 1) else ""
    o = dict(f=f, recent=round(float(m(2022, 2025) / m(2018, 2021)), 2), n=len(s), rate={y: round(v, 3) for y, v in r.items()})
    txt = (f"  {name:14s} x{f['f']} [{f['lo']}-{f['hi']}]{sig} | x{o['recent']:.2f} | n={len(s):5d}  " if f else f"  {name:14s} - ") + \
        " ".join(f"{y % 100:02d}:{v:.2f}" for y, v in r.items())
    return o, txt


def report():
    U = usable()
    T, out = [], {}
    F = pd.read_csv(os.path.join(FL.OUT, "all.csv"), usecols=["id", "lat", "lon"])
    C = pd.read_csv(os.path.join(OUT, "all.csv"), usecols=["id", "lat", "lon"])
    star = lambda d: d.map(U["UW.STAR"]).fillna(False)

    # A. PNSN eq: the method against analyst locations, per year
    P = pnsn_eq()
    T.append(f"A. PNSN eq within {R_PNSN:.0f} km of the summit, located by the method: n located | median error km | "
             "mean east, north offset km | same side as PNSN")
    out["A"] = {}
    for tag, L in (("fixed (2010 stations)", F), ("core (constant set)", C)):
        x = P.merge(L, on="id").dropna(subset=["lat"])
        x["err"] = np.hypot(*offsets(x.lat, x.lon, x.plat, x.plon))
        x["de"], x["dn"] = offsets(x.lat, x.lon, x.plat, x.plon)
        x["side"], _ = sector(x.lat, x.lon)
        x["star"] = star(x.d)
        T.append(f" {tag}: located {len(x)} of {len(P)}")
        rows = {}
        for y, g in x.groupby("year"):
            rows[int(y)] = dict(n=len(g), err=round(float(g.err.median()), 2), de=round(float(g.de.mean()), 2),
                                dn=round(float(g.dn.mean()), 2), same=round(float((g.side == g.psector).mean()), 2))
            r = rows[int(y)]
            T.append(f"   {y}: n={r['n']:4d}  err {r['err']:.1f}  E {r['de']:+.1f} N {r['dn']:+.1f}  same side {r['same']:.2f}")
        if tag.startswith("fixed"):
            T.append("   by STAR usable that day (all years): n | median error | mean E, N offset | same side")
            for k, g in x.groupby("star"):
                T.append(f"     STAR {'up  ' if k else 'down'}: n={len(g):4d}  err {g.err.median():.1f}  E {g.de.mean():+.1f} N {g.dn.mean():+.1f}  same {(g.side == g.psector).mean():.2f}")
            T.append("   PNSN eq truly on the N / W / NW flanks (PNSN side N or W): share the method puts in N or W, STAR up | down")
            nw = x[x.psector.isin(["N", "W"])]
            T.append("     " + " | ".join(f"{(g.side.isin(['N', 'W'])).mean():.2f} (n={len(g)})" for _, g in nw.groupby(~nw.star)))
        out["A"][tag] = rows

    # su with the existing fixed locations: share per side when STAR is up vs down
    S, D, _ = cleaned()
    S["star"] = star(S.d)
    Sf = S.merge(F, on="id", how="left")
    Sf["side"], _ = sector(Sf.lat, Sf.lon)
    Sf["side"] = Sf.side.fillna("unlocated")
    T.append("\nsu, existing fixed locations: share per side on STAR-up vs STAR-down days (same years 2018-25)")
    g = Sf[Sf.year.between(2018, 2025)]
    tab = pd.crosstab(g.side, g.star, normalize="columns").reindex(SIDES + ["unlocated"]).round(3)
    T += ["   side    STAR down  STAR up"] + [f"   {k:9s} {r[False]:.3f}     {r[True]:.3f}" for k, r in tab.iterrows()]
    T.append(f"   events: STAR down {int((~g.star).sum())}, up {int(g.star.sum())}")
    out["star_share"] = tab.to_dict()

    # B. constant station set: su per day by side on days with all CORE stations usable
    core_ok = U[sorted(CORE)].all(axis=1)
    Dc = D[D.d.map(core_ok).fillna(False)]
    Sc = S[S.d.isin(set(Dc.d))].merge(C, on="id", how="left")
    Sc["side"], _ = sector(Sc.lat, Sc.lon)
    Sc["side"] = Sc.side.fillna("unlocated")
    nd = Dc.groupby("year").size()
    T.append(f"\nB. constant station set {sorted(CORE)}: su per day by side, days with all of them usable "
             f"({len(Dc)} of {len(D)} days; per year " + " ".join(f"{y % 100:02d}:{n}" for y, n in nd.items()) + ")")
    T.append(f"   located {Sc.lat.notna().mean():.0%}; group: 15-year factor [90%] | 2022-25 / 2018-21 | su/day by year (years with >= 30 days)")
    out["B"] = {}
    for k in ["all"] + SIDES + ["unlocated"]:
        o, txt = trend_line(k, Sc if k == "all" else Sc[Sc.side == k], Dc)
        out["B"][k] = o
        T.append(txt)
    T.append("\n* = 90% range excludes no change")
    open(os.path.join(TR, "loc_stability.txt"), "w").write("\n".join(T) + "\n")
    json.dump(out, open(os.path.join(TR, "loc_stability.json"), "w"), indent=1, default=str)
    print("\n".join(T))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["relocate", "report"])
    ap.add_argument("--procs", type=int, default=12)
    a = ap.parse_args()
    relocate(a.procs) if a.step == "relocate" else report()
