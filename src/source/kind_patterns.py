"""Where and when do the kinds of su happen, and do they change over the years? Uses catalog_columns.parquet.

Kinds: the four k = 4 source clusters and the falls-and-flows score (sample su, weighted to the clustering pool by
pool_w), and infrasound-confirmed falls (catalog_infra, since Jul 2020: rule fired vs not, magnitude-stratified sample,
so only within-sample contrasts). Storm hours (storm_now) are left out of the season, hour and weather tables: their
shape features are noise-affected.

  season   monthly share of each kind (Pacific time), day-block bootstrap 95% CI
  hour     share by local hour; amplitude = (max - min) of the 3-h smoothed share over its mean
  space    loc_ok events: median surface elevation, distance from the summit, sector shares per kind
  weather  share after new snow / warm days (tmax24 anomaly > 2/3) / rainy (rain72 anomaly > 2/3) vs the rest
  size     median M per kind
  trend    per year: share of each kind and pool-weighted count; slope of the share per decade 2010-2021 (before the
           Sep 2022 network change) with a year-block bootstrap; step = share Sep 2022-2025 minus Jan 2019-Aug 2022,
           same calendar months
  infra    fired vs not: month, hour, elevation, distance, M
  PS_OUT=/data/wsd01/ak287/source/epoch ~/miniconda3/envs/surface/bin/python src/source/kind_patterns.py
Out: W/kind_patterns.json
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import path_site as P                                          # noqa: E402

TZ, SEED, NB = "America/Los_Angeles", 0, 300
NAMES = {0: "long, peaks out of order", 1: "medium, tidy", 2: "slow build-up, long", 3: "short source, grows with distance"}
STEP = pd.Timestamp("2022-09-01", tz="UTC")


def kinds(S):
    K = {f"c{k}": S.src_cluster == k for k in NAMES}
    K["fall_like"] = S.fall_score > 0.7; K["icequake_like"] = S.fall_score < 0.3
    return K


def wshare(m, w):
    return float(np.sum(w[m]) / np.sum(w)) if np.sum(w) else np.nan


def boot_days(S, fn, rng):
    days = S.day.to_numpy(); u, inv = np.unique(days, return_inverse=True)
    idx = pd.Series(np.arange(len(S))).groupby(inv).apply(np.array).to_list()
    out = []
    for _ in range(NB):
        pick = rng.integers(len(u), size=len(u))
        out.append(fn(S.iloc[np.concatenate([idx[i] for i in pick])]))
    return out


def season(S, K, rng):
    def f(X):
        k = kinds(X); w = X.pool_w.to_numpy()
        return {n: [wshare((k[n] & (X.month == m)).to_numpy(), w) / max(wshare((X.month == m).to_numpy(), w), 1e-12) for m in range(1, 13)] for n in k}
    obs = f(S); B = boot_days(S, f, rng)
    return {n: dict(share=np.round(obs[n], 4).tolist(), lo=np.round(np.nanpercentile([b[n] for b in B], 2.5, 0), 4).tolist(),
                    hi=np.round(np.nanpercentile([b[n] for b in B], 97.5, 0), 4).tolist(),
                    peak_month=int(np.nanargmax(obs[n]) + 1), ratio_max_min=round(float(np.nanmax(obs[n]) / max(np.nanmin(obs[n]), 1e-9)), 2)) for n in obs}


def hour(S, K):
    out = {}
    for n, m in K.items():
        sh = np.array([m[S.hour == h].mean() for h in range(24)])
        sm = np.convolve(np.r_[sh[-1], sh, sh[0]], np.ones(3) / 3, "valid")
        out[n] = dict(share=np.round(sh, 4).tolist(), amp=round(float((sm.max() - sm.min()) / sm.mean()), 3), peak_hour=int(np.argmax(sm)))
    return out


def space(S, K):
    X = S[S.loc_ok]; Kx = {n: m[S.loc_ok] for n, m in K.items()}
    secs = sorted(X.sector.dropna().unique())
    out = dict(n=int(len(X)), all=dict(elev=round(float(X.surf_elev_km.median()), 3), dsum=round(float(X.d_summit_km.median()), 2),
                                       sector={s: round(float((X.sector == s).mean()), 3) for s in secs}))
    for n, m in Kx.items():
        Y = X[m]
        out[n] = dict(n=int(len(Y)), elev=round(float(Y.surf_elev_km.median()), 3), dsum=round(float(Y.d_summit_km.median()), 2),
                      sector={s: round(float((Y.sector == s).mean()), 3) for s in secs},
                      share_by_sector={s: round(float(m[X.sector == s].mean()), 3) for s in secs},
                      share_by_elev={f"{a:.1f}-{b:.1f}": round(float(m[(X.surf_elev_km >= a) & (X.surf_elev_km < b)].mean()), 3)
                                     for a, b in [(0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5)]})
    out["n_by_elev"] = {f"{a:.1f}-{b:.1f}": int(((X.surf_elev_km >= a) & (X.surf_elev_km < b)).sum()) for a, b in [(0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 3.5), (3.5, 4.5)]}
    return out


def weather(S, K):
    conds = dict(after_new_snow=S.after_new_snow, warm=S.tmax24_p > 2 / 3, rainy=S.rain72_p > 2 / 3)
    return {n: {c: dict(yes=round(float(m[v].mean()), 4), no=round(float(m[~v].mean()), 4)) for c, v in conds.items()} for n, m in K.items()}


def trend(S, rng):
    K = kinds(S); years = np.arange(2010, 2026)
    sh = {n: np.array([m[S.year == y].mean() for y in years]) for n, m in K.items()}
    pool = S.groupby("year").pool_w.sum().reindex(years).to_numpy()
    out = dict(years=years.tolist(), pool=np.round(pool).astype(int).tolist())
    pre = years <= 2021
    for n in K:
        s = sh[n]; b = np.polyfit(years[pre], s[pre], 1)[0] * 10
        bs = []
        for _ in range(NB):
            i = rng.integers(pre.sum(), size=pre.sum()); yy = years[pre][i]
            if len(np.unique(yy)) > 2:
                bs.append(np.polyfit(yy, s[pre][i], 1)[0] * 10)
        a = S[(S.t >= pd.Timestamp("2019-01-01", tz="UTC")) & (S.t < STEP)]; c = S[S.t >= STEP]
        ma, mc = K[n][a.index], K[n][c.index]
        # same calendar months: average of per-month shares
        step = np.nanmean([mc[c.month == m].mean() - ma[a.month == m].mean() for m in range(1, 13)])
        out[n] = dict(share=np.round(s, 4).tolist(), count=np.round(s * pool).astype(int).tolist(),
                      slope_per_decade_2010_21=round(float(b), 4), slope_ci=[round(float(np.percentile(bs, 2.5)), 4), round(float(np.percentile(bs, 97.5)), 4)],
                      mean_share=round(float(np.mean(s)), 4), step_2022=round(float(step), 4))
    return out


def infra(D):
    X = D[D.infra_fire.notna()].copy(); f = X.infra_fire.astype(bool)
    def cmp(col, fn=np.median):
        return dict(fired=round(float(fn(X[col][f].dropna())), 3), not_fired=round(float(fn(X[col][~f].dropna())), 3))
    return dict(n=int(len(X)), fired=int(f.sum()),
                month_fired=X[f].month.value_counts().sort_index().to_dict(), month_all=X.month.value_counts().sort_index().to_dict(),
                fire_rate_by_month={int(m): round(float(f[X.month == m].mean()), 3) for m in range(1, 13)},
                fire_rate_by_hour3={int(h): round(float(f[(X.hour // 3) == h].mean()), 3) for h in range(8)},
                elev=cmp("surf_elev_km"), dsum=cmp("d_summit_km"), M=cmp("M"),
                fire_rate_by_sector={s: round(float(f[X.sector == s].mean()), 3) for s in sorted(X.sector.dropna().unique())},
                fire_rate_after_new_snow=dict(yes=round(float(f[X.after_new_snow].mean()), 3), no=round(float(f[~X.after_new_snow].mean()), 3)),
                fire_rate_warm=dict(yes=round(float(f[X.tmax24_p > 2 / 3].mean()), 3), no=round(float(f[X.tmax24_p <= 2 / 3].mean()), 3)),
                fall_score=cmp("fall_score", np.mean) if X.fall_score.notna().sum() > 20 else None)


def main():
    rng = np.random.default_rng(SEED)
    D = pd.read_parquet(os.path.join(P.W, "catalog_columns.parquet"))
    lt = D.t.dt.tz_convert(TZ)
    D["month"], D["hour"], D["year"], D["day"] = lt.dt.month, lt.dt.hour, lt.dt.year, lt.dt.floor("D")
    S = D[D.fall_score.notna()].reset_index(drop=True)
    Sq = S[~S.storm_now].reset_index(drop=True); K = kinds(Sq)
    out = dict(n_sample=int(len(S)), n_calm=int(len(Sq)), kinds={**{f"c{k}": v for k, v in NAMES.items()}, "fall_like": "fall_score > 0.7", "icequake_like": "fall_score < 0.3"},
               share={n: round(float(m.mean()), 4) for n, m in K.items()})
    out["season"] = season(Sq, K, rng); print("season", {n: (v["peak_month"], v["ratio_max_min"]) for n, v in out["season"].items()}, flush=True)
    out["hour"] = hour(Sq, K); print("hour", {n: (v["peak_hour"], v["amp"]) for n, v in out["hour"].items()}, flush=True)
    out["space"] = space(Sq, K); print("space", {n: (v["elev"], v["dsum"]) for n, v in out["space"].items() if isinstance(v, dict) and "elev" in v}, flush=True)
    out["weather"] = weather(Sq, K); print("weather", json.dumps(out["weather"]), flush=True)
    out["size"] = {n: round(float(Sq.M[m].median()), 2) for n, m in K.items()}; print("size", out["size"], flush=True)
    out["trend"] = trend(S, rng)
    for n in kinds(S):
        t = out["trend"][n]; print("trend", n, t["mean_share"], "slope/dec", t["slope_per_decade_2010_21"], t["slope_ci"], "step", t["step_2022"], flush=True)
    out["infra"] = infra(D); print("infra", json.dumps(out["infra"]), flush=True)
    json.dump(out, open(os.path.join(P.W, "kind_patterns.json"), "w"), indent=1, default=float)
    print("ALL_DONE")


if __name__ == "__main__":
    main()
