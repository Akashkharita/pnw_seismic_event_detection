"""Profile of the acoustic ("heard") su, 2020-07 to 2025: when, where, what size, and under which weather (9 Dec 2026).

Committee Goal 3 for the one source group that needs no seismic model. Events: every su in the infrasound scan
(direct_shares sample: since 14 Jul 2020, located, <= 10 km from the summit, M >= 0; ~28k, complete, not a subsample).
Per group g the acoustic share a = (F - Q) / (S - Q) (direct_shares): F rule fire rate, Q shifted-rule false-alarm rate,
S mean propagation sensitivity P(rule fires | acoustic source). Two S models (qs_check): pairs conditioned on >= 4 other
arrays (main, best calibrated, a ~17%) and on >= 3 (check, a ~21%); a pattern counts only if both show it.
Acoustic events per group = a x N. Groups: year, month, season, local hour (3-h), sector, elevation band, distance
band, M bin, and ERA5 seasonal-anomaly terciles (snow72, rain72, tmax24, wind24; snow_location.Clim, percentile of
the same calendar window). Weather tests: top minus bottom tercile. 95% CI: day-block bootstrap, models fixed.
Also writes the fired events (rule fires, ~15% are chance alarms) for the dashboard map.
  ~/miniconda3/envs/surface/bin/python src/subtype/heard_profile.py
Out: /data/wsd01/ak287/subtype/infra_scan/heard_profile/ (events.parquet, fired.csv, result.json)
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "source"))
import infra_scan as IS                                        # noqa: E402
import infra_geometry as G                                     # noqa: E402
import qs_check as QS                                          # noqa: E402

O = os.path.join(IS.D, "heard_profile")
NB, SEED, TZ = 300, 0, "America/Los_Angeles"
WVARS = ["snow72", "rain72", "tmax24", "wind24"]
SEASON = {12: "DJF", 1: "DJF", 2: "DJF", 3: "MAM", 4: "MAM", 5: "MAM", 6: "JJA", 7: "JJA", 8: "JJA", 9: "SON", 10: "SON", 11: "SON"}


def build():
    import snow_location as SL
    A = pd.read_parquet(os.path.join(IS.D, "direct", "arrivals.parquet"))
    E = pd.read_parquet(os.path.join(IS.D, "direct", "events.parquet")).reset_index(drop=True)
    A = A[A.id.isin(E.id)]
    P = pd.read_parquet(os.path.join(G.O, "pairs.parquet")); P = P[P.id.isin(E.id)].reset_index(drop=True)
    for cond in (4, 3):
        p, _ = QS.model_p(P, cond)
        E[f"S_c{cond}"] = QS.sens_k(P, p)["S3"].reindex(E.id).fillna(0).to_numpy()
    t = pd.to_datetime(E.t_onset, utc=True); lt = t.dt.tz_convert(TZ)
    E["t"] = t; E["hour"] = lt.dt.hour; E["hb"] = (E.hour // 3 * 3).map(lambda h: f"{h:02d}-{h + 3:02d}")
    E["season"] = E.month.map(SEASON); E["ym"] = lt.dt.strftime("%Y-%m")
    w = SL.weather(); C = SL.Clim(w); W = SL.add_pct(pd.DataFrame({"t": t}), w, C)
    for v in WVARS:
        E[v] = W[v].to_numpy(); E[v + "_p"] = W[v + "_p"].to_numpy()
        E[v + "_t"] = pd.cut(E[v + "_p"], [0, 1 / 3, 2 / 3, 1.0001], labels=["low", "mid", "high"], include_lowest=True).astype(str)
    os.makedirs(O, exist_ok=True); E.drop(columns=["day"]).to_parquet(os.path.join(O, "events.parquet"), index=False)
    return E


def main():
    E = build(); rng = np.random.default_rng(SEED)
    dcode, dn = pd.factorize(E.t.dt.tz_convert(TZ).dt.date)
    boots = [np.bincount(rng.integers(len(dn), size=len(dn)), minlength=len(dn))[dcode].astype(float) for _ in range(NB)]
    V = {k: E[k].to_numpy(float) for k in ["fire", "q", "S_c4", "S_c3"]}

    def a_of(m, w, s):
        F, Q, S = (np.average(V[k][m], weights=w[m]) for k in ("fire", "q", s))
        return (F - Q) / (S - Q)

    def est(m):
        m = np.asarray(m, bool); one = np.ones(len(E)); out = dict(n=int(m.sum()), F=round(float(V["fire"][m].mean()), 4),
                                                                 Q=round(float(V["q"][m].mean()), 4))
        for s, nm in (("S_c4", "a"), ("S_c3", "a_c3")):
            b = [a_of(m, w, s) for w in boots if w[m].sum() > 0]
            a = a_of(m, one, s); out[nm] = [round(float(a), 3)] + np.round(np.percentile(b, [2.5, 97.5]), 3).tolist()
            if nm == "a":
                out["S"] = round(float(V[s][m].mean()), 3); out["n_acoustic"] = round(float(a * m.sum()))
        return out

    res = dict(n=len(E), note="a = (F - Q) / (S - Q); a uses S conditioned on >= 4 arrays (main), a_c3 on >= 3 (check)",
               all=est(np.ones(len(E))), span=[str(E.t.min()), str(E.t.max())])
    groups = dict(year="year", month="month", season="season", hour="hb", sector="sector", elev="eb", dist="db", M="mb",
                  **{v: v + "_t" for v in WVARS})
    for g, col in groups.items():
        res[g] = {str(k): est(E[col] == k) for k in sorted(E[col].dropna().unique(), key=str) if str(k) != "nan"}
        print(g, {k: (v["n"], v["a"], v["a_c3"][0]) for k, v in res[g].items()}, flush=True)

    # weather: high minus low tercile of the seasonal anomaly, both S models
    def diff(col, s):
        hi, lo = (E[col] == "high").to_numpy(), (E[col] == "low").to_numpy(); one = np.ones(len(E))
        d0 = a_of(hi, one, s) - a_of(lo, one, s); b = [a_of(hi, w, s) - a_of(lo, w, s) for w in boots]
        return [round(float(d0), 3)] + np.round(np.percentile(b, [2.5, 97.5]), 3).tolist()
    res["weather_high_minus_low"] = {v: dict(a=diff(v + "_t", "S_c4"), a_c3=diff(v + "_t", "S_c3")) for v in WVARS}
    print("weather", res["weather_high_minus_low"], flush=True)

    # year trend 2021-2025 (2020: few fixed arrays, S 0.07): slope of a per year, bootstrap
    yrs = np.arange(2021, 2026)
    def slope(w, s):
        a = [a_of((E.year == y).to_numpy(), w, s) for y in yrs]; return float(np.polyfit(yrs, a, 1)[0])
    one = np.ones(len(E))
    res["trend_2021_2025_per_yr"] = {nm: [round(slope(one, s), 4)] + np.round(np.percentile([slope(w, s) for w in boots[:150]], [2.5, 97.5]), 4).tolist()
                                     for s, nm in (("S_c4", "a"), ("S_c3", "a_c3"))}
    print("trend", res["trend_2021_2025_per_yr"], flush=True)

    # monthly series (counts of all su and expected acoustic events), for the timeline
    ser = []
    for ym, d in E.groupby("ym"):
        F, Q, S = d.fire.mean(), d.q.mean(), d.S_c4.mean()
        ser.append(dict(ym=ym, n=int(len(d)), fired=int(d.fire.sum()), S=round(float(S), 3),
                        n_acoustic=round(float(len(d) * (F - Q) / (S - Q)), 1) if S - Q > 0.05 else None))
    res["monthly"] = ser
    # all su by month (shape of the full population), for context
    res["all_su_month_share"] = (E.month.value_counts(normalize=True).sort_index().round(4)).to_dict()

    Fd = E[E.fire > 0][["id", "t", "lat", "lon", "M", "surf_elev_km", "d_summit_km", "sector", "n_coh", "month", "year", "hour"]].copy()
    Fd["t"] = Fd.t.dt.tz_convert(TZ).dt.strftime("%Y-%m-%d %H:%M"); Fd.round(4).to_csv(os.path.join(O, "fired.csv"), index=False)
    json.dump(res, open(os.path.join(O, "result.json"), "w"), indent=1, default=str)
    print("all", res["all"]); print("HEARD_PROFILE_DONE", flush=True)


if __name__ == "__main__":
    main()
