"""What else rises before big Rainier rock & ice failures, and where? (follow-up to precursor_storm.py, ledger C67)

All event types rise about x1.1 before the isolated rock & ice failures. Local (more activity near the failure) or
network-wide (wind, hearing, a shared driver)? For the same targets and random times as precursor_storm.py:
  1. su by distance from the failure: 0-3, 3-6, 6-15 km (located su, M >= MC)
  2. non-su events (eq, noise, px) by the distance from the failure to their highest-SNR station: < 4, 4-8, > 8 km
  3. non-su events by label
  4. local excess: the 0-3 km su rise divided by the 6-15 km su rise (same label, same detection), against random
     times; a network-wide driver raises both rings alike
  5. size: median magnitude of the non-su events in the 6 h before vs the month before (more small ones = better
     hearing or more weak sources; bigger ones = real activity)
Each ratio = window before / days -31..-1, with the 95% of random times.

  ~/miniconda3/envs/surface/bin/python src/precursors/precursor_where.py
Out: data/precursors/where.json, where.txt
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from precursors import OUT, EV, km, R_MTN, BG, GAP

MC = -0.1
KINDS = ["rock fall", "ice fall", "large su"]
WINDOWS = {"1 h": 1 / 24, "6 h": 0.25, "24 h": 1.0}
SU_RINGS = [(0, 3), (3, 6), (6, 15)]
OT_RINGS = [(0, 4), (4, 8), (8, 99)]
N_NULL, N_DRAW = 3000, 2000
RNG = np.random.default_rng(4)


def prepare():
    """Counts per window and set for the isolated rock & ice targets (obs) and the random times (nl); each item carries
    its time t0 (s)."""
    E = pd.read_parquet(EV, columns=["id", "t", "label", "lat", "lon", "r_km"])
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "top_station", "M"])
    st_xy = pd.read_csv(os.path.join(HERE, "..", "..", "data", "trends", "stations.csv"))
    st_xy = dict(zip(st_xy.net + "." + st_xy.sta, zip(st_xy.lat, st_xy.lon)))
    E = E.merge(C, on="id")
    S = E[(E.label == "su") & (E.r_km <= R_MTN) & (E.M >= MC)].dropna(subset=["lat"]).sort_values("t")
    O = E[E.label.isin(["eq", "noise", "px"])].copy()
    O["slat"] = O.top_station.map(lambda s: st_xy.get(s, (np.nan, np.nan))[0])
    O["slon"] = O.top_station.map(lambda s: st_xy.get(s, (np.nan, np.nan))[1])
    O = O.sort_values("t")
    print(f"other events without station coordinates: {O.slat.isna().mean():.1%}", flush=True)
    sets = dict(su=(S.t.astype("int64").to_numpy() / 1e9, S.lat.to_numpy(), S.lon.to_numpy(), None, None),
                other=(O.t.astype("int64").to_numpy() / 1e9, O.slat.to_numpy(), O.slon.to_numpy(), O.label.to_numpy(), O.M.to_numpy()))

    def grab(t0, la, lo):
        out = {"t0": t0}
        for name, (tt, a_, b_, lab, mag) in sets.items():
            a, b = np.searchsorted(tt, [t0 + BG[0] * 86400, t0])
            k = np.arange(a, b)
            dt = (tt[k] - t0) / 86400
            r = km(a_[k], b_[k], la, lo)
            bg = (dt >= BG[0]) & (dt < BG[1])
            groups = {}
            for lo_, hi_ in (SU_RINGS if name == "su" else OT_RINGS):
                groups[f"{name} {lo_}-{hi_} km"] = (r >= lo_) & (r < hi_)
            if name == "other":
                for l in ["eq", "noise", "px"]:
                    groups[f"other: {l}"] = lab[k] == l
                pre6 = (dt >= -0.25) & (dt < -GAP)
                out["m_pre"], out["m_bg"] = mag[k][pre6], mag[k][bg]
            for g, m in groups.items():
                e = (m & bg).sum() / (BG[1] - BG[0])
                for wn, d in WINDOWS.items():
                    out[f"{g} {wn}"] = ((m & (dt >= -d) & (dt < -GAP)).sum(), e * d)
        return out

    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601")
    T = T[(T.t >= pd.Timestamp("2010-02-15", tz="UTC")) & T.lat.notna()].reset_index(drop=True)
    t0s = T.t.astype("int64").to_numpy() / 1e9
    iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])
    sel = iso & T.kind.isin(KINDS).to_numpy()
    obs = [grab(t, la, lo) for t, la, lo in zip(t0s[sel], T.lat[sel], T.lon[sel])]
    tgt_days = set(np.floor(t0s / 86400).astype(int))
    months = T.t.dt.tz_localize(None).dt.to_period("M").astype(str).to_numpy()
    tlat, tlon = T.lat[sel].to_numpy(), T.lon[sel].to_numpy()
    nl = []
    while len(nl) < N_NULL:
        mo = pd.Period(RNG.choice(months))
        x = (mo.start_time.tz_localize("UTC") + pd.Timedelta(seconds=float(RNG.uniform(0, mo.days_in_month * 86400)))).timestamp()
        if all(abs(int(x // 86400) - d) > 3 for d in tgt_days):
            i = RNG.integers(0, len(tlat))
            nl.append(grab(x, tlat[i], tlon[i]))
    return obs, nl


def main():
    obs, nl = prepare()

    R, L = {}, [f"isolated rock & ice failures (n={len(obs)}); window before / days {BG[0]:.0f}..{BG[1]:.0f} [random 95%]"]
    keys = [k[:-len(" 1 h")] for k in obs[0] if k.endswith(" 1 h")]
    for g in keys:
        txt, R[g] = [], {}
        for wn in WINDOWS:
            k = f"{g} {wn}"
            n, e = np.sum([o[k] for o in obs], axis=0)
            v = np.array([o[k] for o in nl])
            dr = v[RNG.integers(0, len(v), (N_DRAW, len(obs)))].sum(1)
            q = float(np.quantile(dr[:, 0] / np.maximum(dr[:, 1], 1e-9), .95))
            R[g][wn] = dict(ratio=round(float(n / e), 2) if e else None, random_95=round(q, 2), n=int(n))
            txt.append(f"{wn} x{R[g][wn]['ratio']} [{q:.2f}]")
        L.append(f"  {g:22s} " + "  ".join(txt) + f"   (n in 24 h: {R[g]['24 h']['n']})")
    txt, R["near_over_far"] = [], {}
    for wn in WINDOWS:
        kn, kf = f"su 0-3 km {wn}", f"su 6-15 km {wn}"
        f_ = lambda os_, k: np.sum([o[k] for o in os_], axis=0)
        (a, b), (c, d) = f_(obs, kn), f_(obs, kf)
        v = (a / b) / (c / d)
        ix = RNG.integers(0, len(nl), (N_DRAW, len(obs)))
        an, af = np.array([o[kn] for o in nl])[ix].sum(1), np.array([o[kf] for o in nl])[ix].sum(1)
        q = float(np.quantile((an[:, 0] / np.maximum(an[:, 1], 1e-9)) / np.maximum(af[:, 0] / np.maximum(af[:, 1], 1e-9), 1e-9), .95))
        R["near_over_far"][wn] = dict(ratio=round(float(v), 2), random_95=round(q, 2))
        txt.append(f"{wn} x{v:.2f} [{q:.2f}]")
    L.append(f"\nlocal excess, su 0-3 km rise / su 6-15 km rise: " + "  ".join(txt))
    mp, mb = np.concatenate([o["m_pre"] for o in obs]), np.concatenate([o["m_bg"] for o in obs])
    mpn, mbn = np.concatenate([o["m_pre"] for o in nl]), np.concatenate([o["m_bg"] for o in nl])
    R["other_mag"] = dict(pre=round(float(np.nanmedian(mp)), 2), month=round(float(np.nanmedian(mb)), 2),
                          random_pre=round(float(np.nanmedian(mpn)), 2), random_month=round(float(np.nanmedian(mbn)), 2))
    L.append(f"\nmedian magnitude of non-su events: 6 h before {R['other_mag']['pre']} vs month {R['other_mag']['month']}; "
             f"random times {R['other_mag']['random_pre']} vs {R['other_mag']['random_month']}")
    json.dump(R, open(os.path.join(OUT, "where.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "where.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
