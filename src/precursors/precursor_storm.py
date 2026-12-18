"""Is the build-up before big Rainier failures a shared weather trigger (storm, rain, freeze-thaw) rather than a slope
breaking down? The St Helens storm test (src/helens/helens.py storm) at Rainier, plus the Paradise weather.

For the isolated big events (precursors.py targets, no other target in the 7 days before), per group
(rock & ice = rock falls, ice falls and our largest su; avalanches; debris flows):
  1. su near the source (< R_NEAR km, M >= MC): ratio window before / month before, as in precursor_mags.py
  2. other events: the catalog's non-su events (eq, noise, px; no far_eq) anywhere, unlocated, counted the same way.
     If the whole seismic background rises with the su, a storm or wind is the simpler cause.
  3. weak events: share of the near su seen by only 3 stations (the catalog minimum) in the 6 h before vs the month
     before. Storm-made "events" are weak.
  4. weather: Paradise SNOTEL on the local day of the big event and the day before: precipitation, Tmax, freeze-thaw
     (Tmin < 0 < Tmax). Targets split into dry (< DRY_MM mm over the two days) and wet; each half is compared with
     random times of the same weather class, so a rise on wet days is judged against wet days.
  5. time of day: the 1-h and 6-h windows against the same clock hours on each day of the month before (rockfalls lean
     towards the afternoon, and both su and noise have a daily cycle), and the su rise divided by the other-event rise
     (excess over the background), each against random times.
Random times as in precursors.py (same months as the targets, no target within 3 days), each with the location of a
random target.

  ~/miniconda3/envs/surface/bin/python src/precursors/precursor_storm.py
Out: data/precursors/storm.json, storm.txt
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "trends"))
from precursors import OUT, EV, km, R_NEAR, R_MTN, BG, GAP
from climate import snotel

MC = -0.1
DRY_MM = 2.0
WINDOWS = {"1 h": 1 / 24, "6 h": 0.25, "24 h": 1.0}
GROUPS = {"rock & ice": ["rock fall", "ice fall", "large su"], "avalanche": ["avalanche"], "debris flow": ["debris flow"]}
N_NULL, N_DRAW = 3000, 2000
RNG = np.random.default_rng(3)


def main():
    E = pd.read_parquet(EV, columns=["id", "t", "label", "lat", "lon", "r_km"])
    M = pd.read_parquet("/data/wsd01/ak287/magnitude/magnitudes.parquet", columns=["id", "M"])
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "n_det"])
    S = E[(E.label == "su") & (E.r_km <= R_MTN)].merge(M, on="id").merge(C, on="id").dropna(subset=["M", "lat"])
    S = S[S.M >= MC].sort_values("t").reset_index(drop=True)
    st = S.t.astype("int64").to_numpy() / 1e9
    lat, lon, nd = S.lat.to_numpy(), S.lon.to_numpy(), S.n_det.to_numpy()
    ot = np.sort(E[E.label.isin(["eq", "noise", "px"])].t.astype("int64").to_numpy() / 1e9)

    w = snotel()
    w = w.reindex(pd.date_range(w.index.min(), w.index.max()))
    p2 = w.prcp.rolling(2, min_periods=1).sum()                     # the day and the day before

    def weather(t0):
        d = pd.Timestamp(t0, unit="s", tz="UTC").tz_convert("US/Pacific").tz_localize(None).normalize()
        if d not in w.index:
            return np.nan, np.nan, np.nan
        r = w.loc[d]
        ft = float((r.tmin < 0) & (r.tmax > 0)) if pd.notna(r.tmin) and pd.notna(r.tmax) else np.nan
        return p2.loc[d], r.tmax, ft

    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601")
    T = T[(T.t >= pd.Timestamp("2010-02-15", tz="UTC")) & T.lat.notna()].reset_index(drop=True)
    t0s = T.t.astype("int64").to_numpy() / 1e9
    iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])

    def grab(t0, la, lo):
        a, b = np.searchsorted(st, [t0 + BG[0] * 86400, t0])
        k = np.arange(a, b)
        k = k[km(lat[k], lon[k], la, lo) <= R_NEAR]
        dt = (st[k] - t0) / 86400
        o = dict(dt=dt, weak=nd[k] <= 3)
        bgs = ((dt >= BG[0]) & (dt < BG[1])).sum() / (BG[1] - BG[0])
        bgo = (np.searchsorted(ot, t0 + BG[1] * 86400) - np.searchsorted(ot, t0 + BG[0] * 86400)) / (BG[1] - BG[0])
        days = np.arange(-int(BG[1]), -int(BG[0]))              # 1..30 days back: the same clock hours
        for wn, d in WINDOWS.items():
            o["su " + wn] = (((dt >= -d) & (dt < -GAP)).sum(), bgs * d)
            o["other " + wn] = (np.searchsorted(ot, t0 - GAP * 86400) - np.searchsorted(ot, t0 - d * 86400), bgo * d)
            if d < 1:
                hs = sum(((dt >= -d - k) & (dt < -GAP - k)).sum() for k in days) / len(days)
                ho = sum(np.searchsorted(ot, t0 - (GAP + k) * 86400) - np.searchsorted(ot, t0 - (d + k) * 86400) for k in days) / len(days)
                o["su same hours " + wn] = (o["su " + wn][0], hs)
                o["other same hours " + wn] = (o["other " + wn][0], ho)
        o["p2"], o["tmax"], o["ft"] = weather(t0)
        return o

    obs = [dict(grab(t, la, lo), kind=k) for t, la, lo, k, s in zip(t0s, T.lat, T.lon, T.kind, iso) if s]
    tgt_days = set(np.floor(t0s / 86400).astype(int))
    months = T.t.dt.tz_localize(None).dt.to_period("M").astype(str).to_numpy()
    nl = []
    while len(nl) < N_NULL:
        mo = pd.Period(RNG.choice(months))
        x = (mo.start_time.tz_localize("UTC") + pd.Timedelta(seconds=float(RNG.uniform(0, mo.days_in_month * 86400)))).timestamp()
        if all(abs(int(x // 86400) - d) > 3 for d in tgt_days):
            i = RNG.integers(0, len(T))
            nl.append(grab(x, T.lat[i], T.lon[i]))

    def ratio(os_, key):
        n, e = np.sum([o[key] for o in os_], axis=0)
        return n / e if e else np.nan

    def null95(pool, n, key):
        v = np.array([pool_o[key] for pool_o in pool])
        dr = v[RNG.integers(0, len(v), (N_DRAW, n))].sum(1)
        return float(np.quantile(dr[:, 0] / np.maximum(dr[:, 1], 1e-9), .95))

    def weak(os_, pre):
        sel = [o["weak"][((o["dt"] >= -0.25) & (o["dt"] < -GAP)) if pre else ((o["dt"] >= BG[0]) & (o["dt"] < BG[1]))] for o in os_]
        v = np.concatenate(sel)
        return round(float(v.mean()), 2) if len(v) else None, len(v)

    wet = lambda o: o["p2"] >= DRY_MM
    dry = lambda o: o["p2"] < DRY_MM
    R, L = {}, [f"isolated big events, small su within {R_NEAR} km with M >= {MC}; other = non-su events (eq, noise, px) anywhere; "
                f"window before / days {BG[0]:.0f}..{BG[1]:.0f} [random 95%]"]
    for g, kinds in GROUPS.items():
        og = [o for o in obs if o["kind"] in kinds]
        r = R[g] = dict(n=len(og))
        L.append(f"\n{g} (n={len(og)})")
        for lab in ["su", "other", "su same hours", "other same hours"]:
            txt = []
            for wn in WINDOWS:
                k = f"{lab} {wn}"
                if k not in og[0]:
                    continue
                r[k] = dict(ratio=round(float(ratio(og, k)), 2), random_95=round(null95(nl, len(og), k), 2))
                txt.append(f"{wn} x{r[k]['ratio']} [{r[k]['random_95']}]")
            L.append(f"  {lab:16s} " + "  ".join(txt))
        txt = []
        for wn in WINDOWS:                                          # su rise / other rise, against random times
            ex = ratio(og, f"su {wn}") / ratio(og, f"other {wn}")
            vs = np.array([o[f"su {wn}"] for o in nl]); vo = np.array([o[f"other {wn}"] for o in nl])
            ix = RNG.integers(0, len(nl), (N_DRAW, len(og)))
            ds, do = vs[ix].sum(1), vo[ix].sum(1)
            q = float(np.quantile((ds[:, 0] / np.maximum(ds[:, 1], 1e-9)) / (do[:, 0] / np.maximum(do[:, 1], 1e-9)), .95))
            r[f"excess {wn}"] = dict(ratio=round(float(ex), 2), random_95=round(q, 2))
            txt.append(f"{wn} x{ex:.2f} [{q:.2f}]")
        L.append(f"  {'su / other':16s} " + "  ".join(txt))
        wb, nb = weak(og, True)
        wg, ng = weak(og, False)
        wr = weak(nl, True)[0], weak(nl, False)[0]
        r["weak"] = dict(before=wb, n_before=nb, month=wg, random_before=wr[0], random_month=wr[1])
        L.append(f"  su seen by only 3 stations: 6 h before {wb} (n {nb}), month before {wg}; random times {wr[0]} vs {wr[1]}")
        # weather of the big events vs random times
        pw = np.array([o["p2"] for o in og]); pn = np.array([o["p2"] for o in nl])
        fw = np.array([o["ft"] for o in og]); fn = np.array([o["ft"] for o in nl])
        r["weather"] = dict(wet_share=round(float(np.nanmean(pw >= DRY_MM)), 2), wet_share_random=round(float(np.nanmean(pn >= DRY_MM)), 2),
                            median_p2_mm=round(float(np.nanmedian(pw)), 1), median_p2_random_mm=round(float(np.nanmedian(pn)), 1),
                            freeze_thaw=round(float(np.nanmean(fw)), 2), freeze_thaw_random=round(float(np.nanmean(fn)), 2))
        L.append(f"  weather: wet (>= {DRY_MM} mm over 2 days) {r['weather']['wet_share']:.0%} of big events vs {r['weather']['wet_share_random']:.0%} "
                 f"of random times; freeze-thaw day {r['weather']['freeze_thaw']:.0%} vs {r['weather']['freeze_thaw_random']:.0%}")
        # dry and wet halves, each against random times of the same class
        for cls, f in [("dry", dry), ("wet", wet)]:
            oc, nc = [o for o in og if f(o)], [o for o in nl if f(o)]
            if len(oc) < 5:
                continue
            txt = []
            r[cls] = {"n": len(oc)}
            for wn in WINDOWS:
                k = f"su {wn}"
                r[cls][wn] = dict(ratio=round(float(ratio(oc, k)), 2), random_95=round(null95(nc, len(oc), k), 2))
                txt.append(f"{wn} x{r[cls][wn]['ratio']} [{r[cls][wn]['random_95']}]")
            L.append(f"  su, {cls} days (n={len(oc)}): " + "  ".join(txt))
    json.dump(R, open(os.path.join(OUT, "storm.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "storm.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
