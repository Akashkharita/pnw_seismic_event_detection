"""Negative control for C144: do earthquake durations also get longer after fresh snow? (10 Dec 2026)

If the long-tail excess of su after fresh snow came from storm noise or snow-cover site effects, earthquakes measured
the same way would show it too. Earthquakes: the 1,000 eq of the cluster_v3 sample (same 8-station windows).
Pipeline identical to the su (physics_catalog): env_store.one (velocity band envelopes) -> physics_lab.measure_one ->
physics_catalog.reduce (same point-source station terms) -> event_table (median over stations SNR >= 15, >= 3 stations).
eq have no catalog location: window centre (lat_win, lon_win) if given, else the summit.

Snow defined the same way for su and eq, straight from ERA5 hourly (summit point): snow72 = snowfall in the 72 h before
the event; winter = Nov-Apr (local); fresh = winter and snow72 >= the 75th percentile of nonzero winter snow72 hours;
none = winter and snow72 == 0.
Excess duration: log10 dur_e_bb_r minus OLS on spline(M) (su) or snr3 + n_sta (eq, no M), fitted within each class.
Long tail = excess > 0.2. Same comparison (fresh vs none) for su and eq, day-block bootstrap.

  ~/miniconda3/envs/surface/bin/python src/subtype/eq_control.py [envs]
Out: /data/wsd01/ak287/subtype/eq_control/{env/<id>.npz, eq_events.parquet, summary.txt}
"""
import os, sys, json, warnings
from multiprocessing import Pool
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__)); SRC = os.path.join(HERE, "..", "source")
sys.path.insert(0, HERE); sys.path.insert(0, SRC)
os.environ.setdefault("PS_OUT", "/data/wsd01/ak287/source/epoch")
import path_site as P                                          # noqa: E402
import env_store as ES                                         # noqa: E402
import physics_lab as PL                                       # noqa: E402
import physics_catalog as PCAT                                 # noqa: E402

O = "/data/wsd01/ak287/subtype/eq_control"; ENV = os.path.join(O, "env")
ERA5 = "/data/wsd01/ak287/trends/climate/era5_rainier_hourly.json"
SUMMIT = (46.853, -121.760); TAIL, NB = 0.2, 1000
RNG = np.random.default_rng(3)


def eq_events():
    import moving_source as MS
    H = MS.dem()
    S = pd.read_csv(os.path.join(P.CL, "sample.csv")); E = S[S.label == "eq"].copy()
    E["lat"] = E.lat_win.fillna(SUMMIT[0]) if "lat_win" in E else SUMMIT[0]
    E["lon"] = E.lon_win.fillna(SUMMIT[1]) if "lon_win" in E else SUMMIT[1]
    E = E.assign(kind="eq", cls="eq", group="eq", source="catalog")
    E = E[[os.path.exists(os.path.join(P.CL, "wave_multi", f"{i}.npz")) for i in E.id]]
    E["elev"] = [MS.elev(H, a, b) for a, b in zip(E.lat, E.lon)]
    return E[["id", "kind", "cls", "group", "lat", "lon", "t0", "source", "elev", "n_sta", "snr3"]]


def build_envs():
    os.makedirs(ENV, exist_ok=True); E = eq_events(); E.to_csv(os.path.join(ENV, "events.csv"), index=False)
    with Pool(16, initializer=ES._init, initargs=(ENV, os.path.join(P.CL, "wave_multi"))) as p:
        for i, (eid, s) in enumerate(p.imap_unordered(ES.one, E.to_dict("records"), chunksize=4)):
            if i % 100 == 0:
                print(i, eid, s, flush=True)


def _m(eid):
    PL.ES = ENV
    try:
        return PL.measure_one(eid)
    except Exception:
        return []


def eq_table():
    E = pd.read_csv(os.path.join(ENV, "events.csv")); ids = [i for i in E.id if os.path.exists(os.path.join(ENV, f"{i}.npz"))]
    with Pool(16) as p:
        S = pd.DataFrame([r for rows in p.map(_m, ids, chunksize=8) for r in rows])
    S = PCAT.reduce(S, PCAT.point_fits()); S["approach_km"] = np.nan; V = PCAT.event_table(S)
    V = V.merge(E[["id", "t0", "n_sta", "snr3"]].rename(columns={"n_sta": "n_win"}), on="id")
    V.to_parquet(os.path.join(O, "eq_events.parquet")); return V


def snow72():
    j = json.load(open(ERA5))["hourly"]; s = pd.Series(j["snowfall"], index=pd.to_datetime(j["time"], utc=True)).fillna(0)
    s72 = s.rolling(72, min_periods=36).sum()
    loc = s72.index.tz_convert("America/Los_Angeles"); win = loc.month.isin([11, 12, 1, 2, 3, 4])
    q = s72[win & (s72 > 0)].quantile(0.75)
    return s72, q


def tag(df, tcol, s72, q):
    t = pd.to_datetime(df[tcol], utc=True, format="ISO8601"); h = t.dt.floor("h")
    v = s72.reindex(h).to_numpy(); mo = t.dt.tz_convert("America/Los_Angeles").dt.month
    win = mo.isin([11, 12, 1, 2, 3, 4]).to_numpy()
    df = df.assign(snow72=v, day=t.dt.floor("D").to_numpy())
    df["g"] = np.where(win & (v >= q), "fresh", np.where(win & (v == 0), "none", None)); return df


def compare(df, tag_):
    a, b = df[df.g == "fresh"], df[df.g == "none"]
    ta, tb = (a.ex > TAIL).mean(), (b.ex > TAIL).mean(); dm = a.ex.median() - b.ex.median()
    ga = [g.ex.to_numpy() for _, g in a.groupby("day")]; gb = [g.ex.to_numpy() for _, g in b.groupby("day")]
    R, D = [], []
    for _ in range(NB):
        x = np.concatenate([ga[i] for i in RNG.integers(0, len(ga), len(ga))]); y = np.concatenate([gb[i] for i in RNG.integers(0, len(gb), len(gb))])
        R.append((x > TAIL).mean() / max((y > TAIL).mean(), 1e-9)); D.append(np.median(x) - np.median(y))
    return (f"{tag_}: fresh n {len(a)} vs none n {len(b)}; long tail {ta:.1%} vs {tb:.1%}, ratio {ta / max(tb, 1e-9):.2f} "
            f"[{np.percentile(R, 2.5):.2f},{np.percentile(R, 97.5):.2f}]; median excess {dm:+.3f} [{np.percentile(D, 2.5):+.3f},{np.percentile(D, 97.5):+.3f}]")


def main():
    import statsmodels.formula.api as smf
    if "envs" in sys.argv or not os.path.exists(os.path.join(ENV, "events.csv")):
        build_envs()
    V = eq_table(); s72, q = snow72(); out = [f"fresh = winter snow72 >= {q:.2f} cm (75th pct of nonzero winter hours)"]
    V = V.dropna(subset=["dur_e_bb_r"]); V = V[V.dur_e_bb_r > 0]; V["ld"] = np.log10(V.dur_e_bb_r)
    V["ex"] = smf.ols("ld ~ snr_db + snr3 + C(n_sta)", V).fit().resid
    V = tag(V, "t0", s72, q)
    U = pd.read_parquet("/data/wsd01/ak287/source/epoch/physics_catalog/events.parquet").dropna(subset=["dur_e_bb_r", "M", "d_summit_km"])
    U["ld"] = np.log10(U.dur_e_bb_r); U["ex"] = smf.ols("ld ~ bs(M, df=5) + bs(d_summit_km, df=4) + snr_db + C(n_sta)", U).fit().resid
    U["ex_nom"] = smf.ols("ld ~ snr_db + C(n_sta)", U).fit().resid          # same model form as eq (no M, no distance)
    U = tag(U, "t", s72, q)
    out.append(compare(U, "su (M + distance model)"))
    out.append(compare(U.assign(ex=U.ex_nom), "su (eq-style model: SNR + n_sta only)"))
    out.append(compare(V, f"eq NEGATIVE CONTROL ({len(V)} eq measured)"))
    out.append(f"eq median duration {V.dur_e_bb_r.median():.1f} s; su {U.dur_e_bb_r.median():.1f} s")
    open(os.path.join(O, "summary.txt"), "w").write("\n".join(out) + "\n"); print("\n".join(out)); print("EQCTL_DONE")


if __name__ == "__main__":
    main()
