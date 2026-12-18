"""A magnitude for every catalog event that does not slide with the network.

Per event-station (trends/amps.parquet: peak Z 1-20 Hz ground velocity A, m/s, and its SNR):
    M_ij = b * (log10 A_ij - c_jq) + n * log10 R_ij + k * R_ij + s_j + a
  c_jq  station x quarter gain term of sizes.py (station_terms.csv), re-pinned to LO2 alone: the shape of each
        station's gain changes
  s_j   one offset per station, R_ij hypocentral distance (km)
  a, b, n, k, s_j fitted by least squares to USGS ComCat ML of earthquakes within R_CAL km of the summit that are tied
  to catalog events (validate/matches_comcat.csv), on arrivals with SNR >= SNR_FIT, with ComCat locations and depths.
Event magnitude = median of M_ij over the NEAR_K nearest stations with SNR >= SNR_USE (nearest, because near stations
hear every event every year, while a far station joins only when the event is loud, which made the old size slide
up with the network). Uncertainty = sqrt(per-station calibration scatter^2 / n + spread^2 / n).
Event location, in this order: ComCat (earthquakes), our catalog location (onset_median, else a4; su/px), else the
summit at the surface (flagged: loc_basis = "summit assumed").
Checks (report): fit coefficients and scatter; ComCat residual by year, fitted on even and tested on odd events
(must stay flat 2010-25); su magnitude against an LO2-only magnitude by year (LO2 never changed); magnitude of
completeness per year.

  ~/miniconda3/envs/surface/bin/python src/magnitude/magnitude.py
Out: /data/wsd01/ak287/magnitude/magnitudes.parquet (id, M, M_unc, n_mag, loc_basis, r_near_km), coefs.json;
     data/magnitude/report.txt / .json
"""
import os, sys, json
import numpy as np, pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.sparse.linalg import lsqr

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
W = "/data/wsd01/ak287/magnitude"
OUT = os.path.join(REPO, "data", "magnitude")
SUMMIT = (46.85194, -121.76009, 4.39)          # lat, lon, elevation km
R_CAL, SNR_FIT, SNR_USE, NEAR_K, R_MIN = 40.0, 10.0, 6.0, 3, 1.0


def xy(lat, lon):
    return (np.asarray(lon) - SUMMIT[1]) * 111.32 * np.cos(np.radians(SUMMIT[0])), (np.asarray(lat) - SUMMIT[0]) * 110.57


def load():
    A = pd.read_parquet("/data/wsd01/ak287/trends/amps.parquet")
    A = A[(A.amp > 0) & np.isfinite(A.amp)].copy()
    A["station"] = A.station.astype(str)
    A["la"] = np.log10(A.amp.astype(float))
    L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "tref", "label"]]
    L["q"] = pd.to_datetime(L.tref, utc=True, format="ISO8601").dt.tz_localize(None).dt.to_period("Q").astype(str)
    A = A.merge(L[["id", "q"]], on="id")
    c = pd.read_csv("/data/wsd01/ak287/trends/station_terms.csv")
    # sizes.py pins each quarter to the mean of LON, LO2 and FMW, but FMW was upgraded in 2018 and LON changed
    # instrument in 2019, which pulled every term down ~0.3 after 2019. Re-pin to LO2 alone (its sensor never changed):
    # shift each quarter so that LO2's term stays at its long-term mean; quarters without LO2 take the nearest one's.
    lo = c[c.station == "UW.LO2"].set_index("quarter").c
    qs = sorted(c.quarter.unique())
    lo = pd.Series(lo.reindex(qs).to_numpy()).interpolate(method="nearest").ffill().bfill().set_axis(qs)
    c["c"] = c.c - c.quarter.map(lo - lo.mean())
    A = A.merge(c.rename(columns={"quarter": "q"}), on=["station", "q"], how="left")
    # station-quarters without a term: the station's median term
    A["c"] = A.c.fillna(A.station.map(c.groupby("station").c.median())).fillna(0.0)
    st = pd.read_csv(os.path.join(REPO, "data", "trends", "stations.csv"))
    st["station"] = st.net + "." + st.sta
    sx, sy = xy(st.lat, st.lon)
    st = st.assign(sx=sx, sy=sy, sz=st.elev_m / 1000)[["station", "sx", "sy", "sz"]]
    A = A.merge(st, on="station", how="left").dropna(subset=["sx"])
    # event locations
    cc = pd.read_csv("/data/wsd01/ak287/validate/matches_comcat.csv", low_memory=False)
    cc = cc[(cc.type == "earthquake") & cc.cat_id.notna()].drop_duplicates("cat_id")
    ex, ey = xy(cc.latitude, cc.longitude)
    LOC = pd.DataFrame(dict(id=cc.cat_id, ex=ex, ey=ey, ez=-cc.depth.clip(lower=0), loc_basis="ComCat"))
    E = pd.read_parquet("/data/wsd01/ak287/precursors/events.parquet", columns=["id", "lat", "lon"]).dropna()
    ex, ey = xy(E.lat, E.lon)
    LOC = pd.concat([LOC, pd.DataFrame(dict(id=E.id, ex=ex, ey=ey, ez=np.nan, loc_basis="catalog"))]).drop_duplicates("id")
    A = A.merge(LOC, on="id", how="left")
    A["loc_basis"] = A.loc_basis.fillna("summit assumed")
    A[["ex", "ey"]] = A[["ex", "ey"]].fillna(0.0)
    # surface sources: depth unknown, so 1 km below the station level at least (R_MIN); earthquakes: ComCat depth
    epi = np.hypot(A.ex - A.sx, A.ey - A.sy)
    dz = np.where(A.ez.notna(), A.sz - A.ez, R_MIN)
    A["R"] = np.maximum(np.hypot(epi, dz), R_MIN)
    cal = cc[["cat_id", "mag", "magType", "dist"]].rename(columns={"cat_id": "id", "mag": "M_ref"})
    return A, L, cal


def fit(P):
    """Least squares in the amplitude direction (ComCat M is far less noisy than one station's amplitude, so this
    avoids the flattening that fitting M on log A gives):  log10 A - c = alpha M_ref - beta log10 R - gamma R + site_j."""
    sta = sorted(P.station.unique())
    j = P.station.map({s: i for i, s in enumerate(sta)}).to_numpy()
    X = np.column_stack([P.M_ref, -np.log10(P.R), -P.R])
    S = csr_matrix((np.ones(len(P)), (np.arange(len(P)), j)), shape=(len(P), len(sta)))
    M = hstack([csr_matrix(X), S]).tocsr()
    w = 1 / np.sqrt(P.groupby("id").id.transform("size").to_numpy())   # each earthquake counts once
    y = (P.la - P.c).to_numpy()
    sol = lsqr(M.multiply(w[:, None]).tocsr(), y * w, atol=1e-10, btol=1e-10)[0]
    al, be, ga = sol[:3]
    site = dict(zip(sta, sol[3:]))
    C = dict(alpha=float(al), beta=float(be), gamma=float(ga), site=site)
    Mj = station_mag(P, C)
    res = Mj - P.M_ref
    C["scatter"] = res.groupby(P.station).std().to_dict()
    C["rms"] = float(res.std())
    return C


def station_mag(X, C):
    return (X.la - X.c - X.station.map(C["site"]) + C["beta"] * np.log10(X.R) + C["gamma"] * X.R) / C["alpha"]


def apply(A, C):
    m = A.station.isin(C["site"]) & (A.snr_db >= SNR_USE)
    X = A[m].copy()
    X["Mj"] = station_mag(X, C)
    X["sc"] = X.station.map(C["scatter"]).fillna(C["rms"])
    X = X.sort_values(["id", "R"])
    X["rank"] = X.groupby("id").cumcount()
    X = X[X["rank"] < NEAR_K]
    g = X.groupby("id")
    out = pd.DataFrame(dict(M=g.Mj.median(), n_mag=g.size(), spread=g.Mj.std().fillna(0), sc=g.sc.mean(), r_near_km=g.R.min(),
                            loc_basis=g.loc_basis.first()))
    out["M_unc"] = np.sqrt(out.sc ** 2 / out.n_mag + out.spread ** 2 / out.n_mag)
    return out.drop(columns=["spread", "sc"]).reset_index()


def mc_maxc(m):
    h, e = np.histogram(m, bins=np.arange(-2.5, 4.0, 0.1))
    return round(float(e[np.argmax(h)] + 0.05 + 0.2), 2) if h.sum() > 200 else None


def main():
    os.makedirs(W, exist_ok=True); os.makedirs(OUT, exist_ok=True)
    A, L, cal = load()
    T, rep = [], {}
    P = A[(A.loc_basis == "ComCat") & (A.snr_db >= SNR_FIT)].merge(cal[cal.dist <= R_CAL], on="id")
    P = P[P.magType.isin(["ml"])]
    C = fit(P)
    T.append(f"calibration: {P.id.nunique()} ComCat ML earthquakes within {R_CAL:.0f} km, {len(P)} arrivals (SNR >= {SNR_FIT:.0f} dB)")
    T.append(f"  log10 A - c = {C['alpha']:.3f} M - {C['beta']:.3f} log10 R - {C['gamma']:.4f} R + site   (M rms {C['rms']:.3f})")
    T.append(f"  i.e. one magnitude unit = x{10 ** C['alpha']:.1f} in amplitude; amplitude falls as R^-{C['beta']:.2f} x 10^(-{C['gamma']:.4f} R)")
    T.append("  site term | scatter in M: " + "  ".join(f"{k.split('.')[1]} {v:+.2f}|{C['scatter'].get(k, np.nan):.2f}" for k, v in C["site"].items()))
    rep["coefs"] = C
    json.dump(rep["coefs"], open(os.path.join(W, "coefs.json"), "w"), indent=1)

    # held-out check: fit on even, apply to odd ComCat events, residual by year
    ids = np.array(sorted(P.id.unique()))
    odd = set(ids[1::2])
    Ce = fit(P[~P.id.isin(odd)])
    Mo = apply(A[A.id.isin(odd)], Ce).merge(cal, on="id")
    Mo["year"] = Mo.id.map(L.set_index("id").q.str[:4]).astype(int)
    Mo["res"] = Mo.M - Mo.M_ref
    by = Mo.groupby("year").res.agg(["median", "std", "size"]).round(3)
    T.append("\nheld-out ComCat ML (fit on even, test on odd events): our M - ComCat M by year (median, std, n)")
    T.append("  " + "  ".join(f"{y % 100:02d}: {r['median']:+.2f} ({r['std']:.2f}, {int(r['size'])})" for y, r in by.iterrows()))
    sl = np.polyfit(by.index, by["median"], 1)[0] * 15
    T.append(f"  change over 15 years (linear fit of the yearly medians): {sl:+.2f} magnitude units")
    rep["holdout"] = dict(by_year=by.reset_index().to_dict("records"), slope15=round(float(sl), 3))
    # same check with all stations instead of the nearest ones (what the old size did)
    global NEAR_K
    k0, NEAR_K = NEAR_K, 99
    Ma = apply(A[A.id.isin(odd)], Ce).merge(cal, on="id")
    NEAR_K = k0
    Ma["year"] = Ma.id.map(L.set_index("id").q.str[:4]).astype(int)
    ba = (Ma.M - Ma.M_ref).groupby(Ma.year).median()
    T.append("  for comparison, median over ALL stations with SNR >= 6 dB: " + "  ".join(f"{y % 100:02d}: {v:+.2f}" for y, v in ba.items())
             + f"  (15-year change {np.polyfit(ba.index, ba.values, 1)[0] * 15:+.2f})")

    # is it PNSN? the same held-out ComCat events with an LO2-only magnitude (LO2's sensor never changed)
    lo = A[A.id.isin(odd) & (A.station == "UW.LO2") & (A.snr_db >= SNR_USE)].copy()
    lo["M_lo2"] = station_mag(lo, Ce)
    lo = lo.merge(cal, on="id")
    lo["year"] = lo.id.map(L.set_index("id").q.str[:4]).astype(int)
    bl = (lo.M_lo2 - lo.M_ref).groupby(lo.year).median()
    T.append("  LO2 alone, same events: " + "  ".join(f"{y % 100:02d}: {v:+.2f}" for y, v in bl.items())
             + f"  (15-year change {np.polyfit(bl.index, bl.values, 1)[0] * 15:+.2f})")
    rep["holdout_lo2"] = {int(k): round(float(v), 3) for k, v in bl.items()}

    # everything
    Mall = apply(A, C)
    Mall = Mall.merge(L[["id", "label", "q"]], on="id", how="right")
    Mall["year"] = Mall.q.str[:4].astype(int)
    Mall.drop(columns="q").to_parquet(os.path.join(W, "magnitudes.parquet"), index=False)
    T.append(f"\nall events: {len(Mall)}; with a magnitude {Mall.M.notna().mean():.1%}; location basis "
             + json.dumps(Mall.loc_basis.value_counts(normalize=True).round(3).to_dict()))
    T.append("  by label, median M [10-90%]: " + "  ".join(f"{k} {g.M.median():.2f} [{g.M.quantile(.1):.2f}, {g.M.quantile(.9):.2f}]"
                                                         for k, g in Mall.dropna(subset=["M"]).groupby("label")))
    T.append(f"  median uncertainty {Mall.M_unc.median():.2f}; with 1 station only {(Mall.n_mag == 1).mean():.1%}")

    # su against an LO2-only magnitude, near-summit su (LO2 never changed): offset by year
    lo = A[(A.station == "UW.LO2") & (A.snr_db >= SNR_USE)].copy()
    lo["M_lo2"] = station_mag(lo, C)
    S = Mall[Mall.label == "su"].merge(lo[["id", "M_lo2", "R"]], on="id")
    S = S[S.r_near_km <= 5]
    d = (S.M - S.M_lo2).groupby(S.year).median()
    T.append("\nsu near the summit: our M - LO2-only M by year (should stay flat; LO2 is the one sensor that never changed)")
    T.append("  " + "  ".join(f"{y % 100:02d}: {v:+.2f}" for y, v in d.items()) + f"  (15-year change {np.polyfit(d.index, d.values, 1)[0] * 15:+.2f})")
    rep["su_vs_lo2"] = {int(k): round(float(v), 3) for k, v in d.items()}

    mc = {int(y): mc_maxc(g.M.dropna()) for y, g in Mall[Mall.label == "su"].groupby("year")}
    T.append("\nsu magnitude of completeness by year (maximum curvature + 0.2): " + "  ".join(f"{y % 100:02d}: {v}" for y, v in mc.items()))
    rep["mc_su"] = mc
    open(os.path.join(OUT, "report.txt"), "w").write("\n".join(T) + "\n")
    json.dump(rep, open(os.path.join(OUT, "report.json"), "w"), indent=1, default=float)
    print("\n".join(T))


if __name__ == "__main__":
    main()
