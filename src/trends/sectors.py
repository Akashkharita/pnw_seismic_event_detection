"""Surface-event counts by sector around the summit (glacier groups): can rises on some glaciers cancel falls on others?

Counts: old-rule su with old-site labels (old_trend.py), per day with all four old sites usable.
Locations: the 2010 station set only (fixed_loc.py), so the location cannot shift as stations are added.
Sectors by azimuth from the summit (Columbia Crest) of the fixed location, 1.5-9 km out; < 1.5 km = summit, > 9 km = far:
    NE Winthrop / Emmons 15-85, E Fryingpan / Ingraham / Cowlitz 85-145, S Paradise / Nisqually / Wilson / Kautz 145-205,
    SW Success / Pyramid / Tahoma 205-255, W Puyallup / Mowich / Edmunds 255-315, N Russell / Carbon 315-15.
Typical location error is 2.5-3 km (~40 deg of azimuth at 4 km), so neighbouring sectors leak into each other.
Check: the sector of the fixed location against the PNSN analyst location of PNSN su, per era.

  ~/miniconda3/envs/surface/bin/python src/trends/sectors.py
Out: data/trends/sectors.txt, sectors.json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from old_trend import old_rule, factor, TR, MIN_FULL, ERAS

SUMMIT = (46.85194, -121.76009)
SECTORS = [("NE", "Winthrop, Emmons", 15, 85), ("E", "Fryingpan, Ingraham, Cowlitz", 85, 145),
           ("S", "Nisqually, Wilson, Kautz", 145, 205), ("SW", "Success, Pyramid, Tahoma", 205, 255),
           ("W", "Puyallup, Mowich, Edmunds", 255, 315), ("N", "Russell, Carbon", 315, 375)]
R_IN, R_OUT, BIG = 1.5, 9.0, -6.6


def sector(lat, lon):
    x = (np.asarray(lon) - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0]))
    y = (np.asarray(lat) - SUMMIT[0]) * 110.57
    r, az = np.hypot(x, y), np.degrees(np.arctan2(x, y)) % 360
    out = np.full(len(r), None, object)
    for k, _, a, b in SECTORS:
        out[((az >= a) & (az < b)) | ((az + 360 >= a) & (az + 360 < b))] = k
    out[r < R_IN] = "summit"; out[r > R_OUT] = "far"; out[~np.isfinite(r)] = None
    return out, r


def main():
    E, O, full = old_rule()
    F = pd.read_csv("/data/wsd01/ak287/trends/fixed_loc/all.csv")
    O = O.merge(F[["id", "lat", "lon"]], on="id", how="left")
    O["sector"], O["r_km"] = sector(O.lat, O.lon)
    su = O[O.old_label == "su"]
    yrs = list(range(2010, 2026))
    fdy = pd.Series(1, index=full).groupby(full.year).sum().reindex(yrs, fill_value=0)
    ok_y = [y for y in yrs if fdy[y] >= MIN_FULL]
    rate = lambda x: {y: (round(float((x.year == y).sum() / fdy[y]), 3) if y in ok_y else None) for y in yrs}
    names = [s[0] for s in SECTORS] + ["summit", "far"]
    T = [f"old-rule su: {len(su)}; with a fixed-network location: {su.lat.notna().mean():.2f}",
         "share per sector: " + json.dumps(su.sector.value_counts(normalize=True).round(3).to_dict())]
    loc_rate = {y: round(float(su.lat[su.year == y].notna().mean()), 2) for y in ok_y}
    T.append("located share per year: " + json.dumps(loc_rate))

    # check: PNSN su, fixed location sector vs analyst location sector, per era
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    p = p[(p.cls == "su") & p.cat_id.notna()][["cat_id", "lat", "lon"]].rename(columns={"cat_id": "id", "lat": "plat", "lon": "plon"})
    P = p.merge(O[["id", "year", "lat", "lon", "sector"]], on="id").dropna(subset=["lat"])
    P["psector"], _ = sector(P.plat, P.plon)
    P = P[P.psector.isin([s[0] for s in SECTORS])]
    chk = {}
    T.append("\ncheck vs PNSN su locations (PNSN in a flank sector): same sector | neighbouring | other, per era")
    order = [s[0] for s in SECTORS]
    nb = lambda a, b: a in order and b in order and (abs(order.index(a) - order.index(b)) in (1, 5))
    for era, (a, b) in ERAS.items():
        g = P[P.year.between(a, b)]
        same = (g.sector == g.psector).mean(); nei = np.mean([nb(x, y) for x, y in zip(g.sector, g.psector)])
        chk[era] = dict(n=len(g), same=round(float(same), 2), neighbour=round(float(nei), 2))
        T.append(f"  {era}: n={len(g)} same {same:.2f} neighbour {nei:.2f} other {1 - same - nei:.2f}")
    T.append("  PNSN sector counts: " + json.dumps(P.psector.value_counts().to_dict()))

    rates, fac = {}, {}
    for size, x in [("all", su), ("big", su[su.S >= BIG]), ("big_summer", su[(su.S >= BIG) & su.dayt.dt.month.isin([6, 7, 8, 9])])]:
        rates[size] = {k: rate(x[x.sector == k]) for k in names}
        fac[size] = {k: factor(v) for k, v in rates[size].items()}
        T.append(f"\n{size}: per day by sector, 15-year factor [90% range]")
        for k in names:
            v = rates[size][k]; f = fac[size][k]
            T.append(f"  {k:6s} mean {np.mean([q for q in v.values() if q is not None]):.3f}/day  "
                     + (f"x{f['f']} [{f['lo']}-{f['hi']}]" if f else "-") + "  " + " ".join(f"{y % 100:02d}:{q}" for y, q in v.items() if q is not None))
    sec = [dict(key=k, glaciers=g, a=a, b=b) for k, g, a, b in SECTORS]
    pts = su[su.lat.notna() & (su.r_km <= 12)].sample(min(6000, int(su.lat.notna().sum())), random_state=0)
    json.dump(dict(sectors=sec, r_in=R_IN, r_out=R_OUT, rates=rates, factors=fac, check=chk, ok_years=ok_y, located=loc_rate,
                   pts=dict(lat=pts.lat.round(4).tolist(), lon=pts.lon.round(4).tolist(), big=(pts.S >= BIG).astype(int).tolist(), year=pts.year.tolist())),
              open(os.path.join(TR, "sectors.json"), "w"), default=lambda o: None if o != o else (int(o) if isinstance(o, np.integer) else float(o)))
    open(os.path.join(TR, "sectors.txt"), "w").write("\n".join(T))
    print("\n".join(T))


if __name__ == "__main__":
    main()
