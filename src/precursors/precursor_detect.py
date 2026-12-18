"""Is the precursory rise real, or do we just hear tiny events better near an active source? (open item 2)

For the isolated big events (precursors.py targets, no other target in the 7 days before), small su within R_NEAR km:
  1. completeness: magnitude of completeness (maximum curvature + 0.2) of the stacked magnitudes in the 7 days before
     and in the month before (days -31..-1); the same difference at random times. A lower Mc before = better hearing.
  2. cut sweep: the count ratio (window before / month before) with magnitude cuts CUTS. Events well above every Mc
     are detected every time, so a rise that holds at high cuts cannot come from better hearing.
  3. b-value (Aki, bin 0.1) before vs month before above each cut, with the random-time range of the change.
  4. hearing: median number of detecting stations per small event of the same magnitude (0.2-0.5) before vs month
     before; more stations at the same size would mean better hearing.
Random times as in precursors.py (same months as the targets, no target within 3 days).

  ~/miniconda3/envs/surface/bin/python src/precursors/precursor_detect.py
Out: data/precursors/detect.json, detect.txt
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from precursors import OUT, EV, km, R_NEAR, R_MTN, BG, GAP

CUTS = [-0.1, 0.1, 0.3, 0.5]
WINDOWS = {"1 h": 1 / 24, "24 h": 1.0, "7 d": 7.0}
N_NULL, N_DRAW = 2000, 2000
RNG = np.random.default_rng(2)


def mc_maxc(m):
    if len(m) < 100:
        return np.nan
    h, e = np.histogram(m, bins=np.arange(-2.0, 3.0, 0.1))
    return float(e[np.argmax(h)] + 0.05 + 0.2)


def bval(m, cut):
    m = m[m >= cut]
    return np.log10(np.e) / (m.mean() - (cut - 0.05)) if len(m) >= 20 else np.nan


def main():
    E = pd.read_parquet(EV, columns=["id", "t", "label", "lat", "lon", "r_km"])
    M = pd.read_parquet("/data/wsd01/ak287/magnitude/magnitudes.parquet", columns=["id", "M"])
    C = pd.read_parquet("/data/wsd01/ak287/final/catalog.parquet", columns=["id", "n_det"])
    E = E[(E.label == "su") & (E.r_km <= R_MTN)].merge(M, on="id").merge(C, on="id").dropna(subset=["M", "lat"]).sort_values("t").reset_index(drop=True)
    tt = E.t.astype("int64").to_numpy() / 1e9
    lat, lon, mag, ndet = E.lat.to_numpy(), E.lon.to_numpy(), E.M.to_numpy(), E.n_det.to_numpy()
    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601")
    T = T[(T.t >= pd.Timestamp("2010-02-15", tz="UTC")) & T.lat.notna()].reset_index(drop=True)
    t0s = T.t.astype("int64").to_numpy() / 1e9
    iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])

    def grab(t0, la, lo):
        a, b = np.searchsorted(tt, [t0 + BG[0] * 86400, t0])
        k = np.arange(a, b)
        k = k[km(lat[k], lon[k], la, lo) <= R_NEAR]
        dt = (tt[k] - t0) / 86400
        return dict(dt=dt, m=mag[k], nd=ndet[k])

    obs = [grab(t, la, lo) for t, la, lo, s in zip(t0s, T.lat, T.lon, iso) if s]
    tgt_days = set(np.floor(t0s / 86400).astype(int))
    months = T.t.dt.tz_localize(None).dt.to_period("M").astype(str).to_numpy()
    nl = []
    while len(nl) < N_NULL:
        mo = pd.Period(RNG.choice(months))
        x = (mo.start_time.tz_localize("UTC") + pd.Timedelta(seconds=float(RNG.uniform(0, mo.days_in_month * 86400)))).timestamp()
        if all(abs(int(x // 86400) - d) > 3 for d in tgt_days):
            i = RNG.integers(0, len(T))
            nl.append(grab(x, T.lat[i], T.lon[i]))

    def pre(o, d=7.0):
        return (o["dt"] >= -d) & (o["dt"] < -GAP)

    def bgm(o):
        return (o["dt"] >= BG[0]) & (o["dt"] < BG[1])

    L, R = [f"isolated big events: {len(obs)}; small su within {R_NEAR} km; random times {N_NULL}"], {}
    # 1. completeness before vs month before
    mc_pre = mc_maxc(np.concatenate([o["m"][pre(o)] for o in obs]))
    mc_bg = mc_maxc(np.concatenate([o["m"][bgm(o)] for o in obs]))
    dn = []
    for _ in range(500):
        pk = [nl[i] for i in RNG.integers(0, len(nl), len(obs))]
        dn.append(mc_maxc(np.concatenate([o["m"][pre(o)] for o in pk])) - mc_maxc(np.concatenate([o["m"][bgm(o)] for o in pk])))
    dn = np.array(dn)[np.isfinite(dn)]
    R["mc"] = dict(before=mc_pre, month=mc_bg, change=round(mc_pre - mc_bg, 2), random_05=round(float(np.quantile(dn, .05)), 2),
                   random_95=round(float(np.quantile(dn, .95)), 2))
    L.append(f"\n1. completeness (max curvature + 0.2): 7 days before Mc {mc_pre:.2f}, month before {mc_bg:.2f}, change {mc_pre - mc_bg:+.2f} "
             f"(random 5-95%: {R['mc']['random_05']:+.2f} to {R['mc']['random_95']:+.2f}); negative = smaller events heard before")

    # 2-3. cut sweep: count ratio and b-value
    L.append("\n2-3. by magnitude cut: count ratio before / month before [random 95%] ; b 7 days before vs month before, change [random 5-95%]")
    R["cuts"] = {}
    for cut in CUTS:
        r = R["cuts"][str(cut)] = {}
        txt = []
        for w, d in WINDOWS.items():
            def ratio_parts(o):
                mm = o["m"] >= cut
                return ((pre(o, d) & mm).sum(), (bgm(o) & mm).sum() / (BG[1] - BG[0]) * d)
            n, e = np.sum([ratio_parts(o) for o in obs], axis=0)
            nv = np.array([ratio_parts(o) for o in nl])
            dr = nv[RNG.integers(0, len(nv), (N_DRAW, len(obs)))].sum(1)
            q = np.quantile(dr[:, 0] / np.maximum(dr[:, 1], 1e-9), .95)
            r[w] = dict(n=int(n), expected=round(float(e), 1), ratio=round(float(n / e), 2) if e else None, random_95=round(float(q), 2))
            txt.append(f"{w} x{r[w]['ratio']} [{r[w]['random_95']}] (n {int(n)})")
        bp = bval(np.concatenate([o["m"][pre(o)] for o in obs]), cut)
        bb = bval(np.concatenate([o["m"][bgm(o)] for o in obs]), cut)
        db = []
        for _ in range(500):
            pk = [nl[i] for i in RNG.integers(0, len(nl), len(obs))]
            db.append(bval(np.concatenate([o["m"][pre(o)] for o in pk]), cut) - bval(np.concatenate([o["m"][bgm(o)] for o in pk]), cut))
        db = np.array(db)[np.isfinite(db)]
        r["b"] = dict(before=round(float(bp), 2), month=round(float(bb), 2), change=round(float(bp - bb), 2),
                      random_05=round(float(np.quantile(db, .05)), 2), random_95=round(float(np.quantile(db, .95)), 2))
        L.append(f"  M >= {cut:+.1f}: " + "  ".join(txt) + f" ; b {r['b']['before']} vs {r['b']['month']}, change {r['b']['change']:+.2f} "
                 f"[{r['b']['random_05']:+.2f}, {r['b']['random_95']:+.2f}]")

    # 4. hearing: stations per event at the same magnitude
    def nd_med(sel_fn, os_):
        v = np.concatenate([o["nd"][sel_fn(o) & (o["m"] >= 0.2) & (o["m"] < 0.5)] for o in os_])
        return float(np.median(v)) if len(v) else np.nan, len(v)
    a, na = nd_med(pre, obs)
    b, nb = nd_med(bgm, obs)
    an, _ = nd_med(pre, nl)
    bn, _ = nd_med(bgm, nl)
    R["hearing"] = dict(before=a, n_before=na, month=b, n_month=nb, random_before=an, random_month=bn)
    L.append(f"\n4. detecting stations per small event of M 0.2-0.5 (median): 7 days before {a:.0f} (n {na}), month before {b:.0f} (n {nb}); "
             f"random times {an:.0f} vs {bn:.0f}")
    json.dump(R, open(os.path.join(OUT, "detect.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "detect.txt"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
