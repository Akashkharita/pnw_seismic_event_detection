"""Precursors with magnitudes (magnitude/magnitudes.parquet): the precursors.py targets, near the source (< R_NEAR km).
  fair count   events with M >= MC only (complete in every year), window before / month before (days -31..-1)
  mean M       mean magnitude (M >= MC) in the window minus that of the month before: positive means the small events
               get larger, not only more numerous (a summed energy is dominated by single events and too unstable here)
  b-value      Aki maximum likelihood on M >= MC, stacked over all targets of a type: the 7 days before vs the month before;
               b drops when larger events become more common (cracks joining up)
  size         fair-count ratio for targets split by their own magnitude (lower / upper half)
Each compared with the same number at random times (precursors.py null rules: same months, no target within 3 days).

  ~/miniconda3/envs/surface/bin/python src/precursors/precursor_mags.py
Out: data/precursors/mags.json, mags.txt
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from precursors import OUT, EV, km, R_NEAR, R_MTN, BG, GAP

MC, DM = -0.1, 0.1
ALONE_DM = 0.5                       # "alone": nothing within 0.5 magnitude units of the big event nearby in the week before
WINDOWS = {"1 h": 1 / 24, "24 h": 1.0, "7 d": 7.0}
N_NULL, N_DRAW = 2000, 2000
RNG = np.random.default_rng(1)


def main():
    E = pd.read_parquet(EV, columns=["id", "t", "label", "lat", "lon", "r_km"])
    M = pd.read_parquet("/data/wsd01/ak287/magnitude/magnitudes.parquet", columns=["id", "M"])
    E = E[(E.label == "su") & (E.r_km <= R_MTN)].merge(M, on="id").dropna(subset=["M", "lat"]).sort_values("t").reset_index(drop=True)
    tt = E.t.astype("int64").to_numpy() / 1e9
    lat, lon, mag = E.lat.to_numpy(), E.lon.to_numpy(), E.M.to_numpy()
    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    T["t"] = pd.to_datetime(T.t, utc=True, format="ISO8601")
    T = T[(T.t >= pd.Timestamp("2010-02-15", tz="UTC")) & T.lat.notna()].reset_index(drop=True)
    T = T.merge(M.rename(columns={"M": "M_target"}), on="id", how="left")
    t0s = T.t.astype("int64").to_numpy() / 1e9
    iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])

    def near(t0, la, lo):
        a, b = np.searchsorted(tt, [t0 + BG[0] * 86400, t0])
        k = np.arange(a, b)
        return k[km(lat[k], lon[k], la, lo) <= R_NEAR]

    def stats_at(t0, la, lo):
        k = near(t0, la, lo)
        dt = (tt[k] - t0) / 86400
        m = mag[k]
        bg = (dt >= BG[0]) & (dt < BG[1])
        bgc = (m[bg] >= MC).sum() / (BG[1] - BG[0])
        mb = m[bg & (m >= MC)]
        out = dict(bg_m=mb)
        for w, d in WINDOWS.items():
            s = (dt >= -d) & (dt < -GAP) & (m >= MC)
            out[w] = (int(s.sum()), bgc * d, float(m[s].sum()), float(mb.sum()) * d / (BG[1] - BG[0]))   # count, expected, sum M, sum M expected
        out["pre7_m"] = m[(dt >= -7) & (dt < -GAP) & (m >= MC)]
        return out

    def bval(m):
        m = m[m >= MC]
        return (np.log10(np.e) / (m.mean() - (MC - DM / 2)), len(m)) if len(m) >= 20 else (np.nan, len(m))

    obs = [stats_at(t, la, lo) for t, la, lo in zip(t0s, T.lat, T.lon)]
    tgt_days = set(np.floor(t0s / 86400).astype(int))
    months = T.t.dt.tz_localize(None).dt.to_period("M").astype(str).to_numpy()
    null, j = [], []
    while len(null) < N_NULL:
        m = pd.Period(RNG.choice(months))
        x = (m.start_time.tz_localize("UTC") + pd.Timedelta(seconds=float(RNG.uniform(0, m.days_in_month * 86400)))).timestamp()
        if all(abs(int(x // 86400) - d) > 3 for d in tgt_days):
            null.append(x); j.append(RNG.integers(0, len(T)))
    nl = [stats_at(x, T.lat[i], T.lon[i]) for x, i in zip(null, j)]

    res, lines = {}, [f"near-source su (< {R_NEAR} km) with a magnitude; complete above M {MC}; windows end 2 min before the big event",
                      "group (n): window  count ratio [random 95%]  mean-M change [random 5-95%] ; b before 7 d vs month before [random 5-95% of the change]"]
    kinds = ["all targets", "rock fall", "ice fall", "avalanche", "debris flow", "large su"]
    for sub, sm in [("all", np.ones(len(T), bool)), ("isolated", iso)]:
        res[sub] = {}
        for grp in kinds:
            sel = sm & ((T.kind == grp).to_numpy() if grp != "all targets" else np.ones(len(T), bool))
            oo = [o for o, s in zip(obs, sel) if s]
            if len(oo) < 3:
                continue
            r = res[sub][grp] = {"n": len(oo)}
            txt = []
            for w in WINDOWS:
                n, e, sm_, se = (sum(o[w][i] for o in oo) for i in range(4))
                nv = np.array([o[w] for o in nl])
                dr = nv[RNG.integers(0, len(nv), (N_DRAW, len(oo)))].sum(1)
                rc = dr[:, 0] / np.maximum(dr[:, 1], 1e-9)
                dm = dr[:, 2] / np.maximum(dr[:, 0], 1) - dr[:, 3] / np.maximum(dr[:, 1], 1e-9)       # mean M before - mean M in the month
                dmo = sm_ / max(n, 1) - se / max(e, 1e-9)
                r[w] = dict(count=round(n / e, 2) if e else None, count_95=round(float(np.quantile(rc, .95)), 2),
                            dmeanM=round(float(dmo), 3), dmeanM_05=round(float(np.quantile(dm, .05)), 3), dmeanM_95=round(float(np.quantile(dm, .95)), 3))
                txt.append(f"{w}: x{r[w]['count']} [{r[w]['count_95']}]  dM {r[w]['dmeanM']:+.2f} [{r[w]['dmeanM_05']:+.2f},{r[w]['dmeanM_95']:+.2f}]")
            b_pre, n_pre = bval(np.concatenate([o["pre7_m"] for o in oo]))
            b_bg, n_bg = bval(np.concatenate([o["bg_m"] for o in oo]))
            db_null = []
            for _ in range(500):
                pick = [nl[i] for i in RNG.integers(0, len(nl), len(oo))]
                bp, _ = bval(np.concatenate([o["pre7_m"] for o in pick])); bb, _ = bval(np.concatenate([o["bg_m"] for o in pick]))
                db_null.append(bp - bb)
            db_null = np.array(db_null)[np.isfinite(db_null)]
            r["b"] = dict(before=round(float(b_pre), 2), n_before=int(n_pre), month=round(float(b_bg), 2), n_month=int(n_bg),
                          change=round(float(b_pre - b_bg), 2), null_05=round(float(np.quantile(db_null, .05)), 2), null_95=round(float(np.quantile(db_null, .95)), 2))
            lines.append(f"  [{sub}] {grp:11s} (n={len(oo):3d}) " + "   ".join(txt) +
                         f" ; b {r['b']['before']} (n {n_pre}) vs {r['b']['month']} (n {n_bg}), change {r['b']['change']:+} [{r['b']['null_05']}, {r['b']['null_95']}]")
    # size scaling: our largest su split by their own magnitude
    # size: is the build-up stronger before bigger big events? Split at the median magnitude within each set:
    #   all       every target with a magnitude
    #   isolated  no other listed big event in the 7 days before
    #   alone     stricter: no event within R_NEAR km in the 7 days before with M >= the target's M - ALONE_DM
    # The difference upper - lower half is tested by shuffling targets between the halves (one-sided p).
    tm = T.M_target.to_numpy()
    def is_alone(t, la, lo, m):
        if not np.isfinite(m):
            return False
        k = near(t, la, lo)
        return not np.any((tt[k] > t - 7 * 86400) & (tt[k] < t - GAP * 86400) & (mag[k] >= m - ALONE_DM))
    alone = np.array([is_alone(t, la, lo, m) for t, la, lo, m in zip(t0s, T.lat, T.lon, tm)])
    lines.append(f"\nsize: fair-count ratio by the big event's own magnitude (lower / upper half of each set) [random 95%]; "
                 f"difference upper - lower and its shuffle p")
    res["size"] = {}

    def ratio(oo, w):
        return sum(o[w][0] for o in oo) / max(sum(o[w][1] for o in oo), 1e-9)
    for sub, sm in [("all", np.ones(len(T), bool)), ("isolated", iso), ("alone", alone)]:
        ok = np.isfinite(tm) & sm
        med = float(np.median(tm[ok]))
        idx = np.where(ok)[0]
        up = tm[idx] >= med
        res["size"][sub] = {"median_M": round(med, 2), "n": int(ok.sum())}
        for half, hs in [("lower", ~up), ("upper", up)]:
            oo = [obs[i] for i in idx[hs]]
            row, q95 = {}, {}
            for w in WINDOWS:
                row[w] = round(ratio(oo, w), 2)
                nv = np.array([o[w][:2] for o in nl])
                dr = nv[RNG.integers(0, len(nv), (N_DRAW, len(oo)))].sum(1)
                q95[w] = round(float(np.quantile(dr[:, 0] / np.maximum(dr[:, 1], 1e-9), .95)), 2)
            res["size"][sub][half] = dict(n=len(oo), ratio=row, random_95=q95)
        diff, pval = {}, {}
        for w in WINDOWS:
            d0 = res["size"][sub]["upper"]["ratio"][w] - res["size"][sub]["lower"]["ratio"][w]
            ds = []
            for _ in range(2000):
                p = RNG.permutation(up)
                ds.append(ratio([obs[i] for i in idx[p]], w) - ratio([obs[i] for i in idx[~p]], w))
            diff[w], pval[w] = round(d0, 2), round(float((np.array(ds) >= d0).mean()), 3)
        res["size"][sub]["diff"], res["size"][sub]["p"] = diff, pval
        for half in ("lower", "upper"):
            r = res["size"][sub][half]
            lines.append(f"  {sub:8s} {half} half (M {'<' if half == 'lower' else '>='} {med:.2f}, n={r['n']}): "
                         + "  ".join(f"{w} x{r['ratio'][w]} [{r['random_95'][w]}]" for w in WINDOWS))
        lines.append(f"  {sub:8s} upper - lower: " + "  ".join(f"{w} {diff[w]:+.2f} (p {pval[w]})" for w in WINDOWS))
    json.dump(res, open(os.path.join(OUT, "mags.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "mags.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
