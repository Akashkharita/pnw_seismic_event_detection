"""Event sizes, completeness and the positive controls of the trend test (step 2 of the trend analysis).

Size S (log10 m/s): every event-station peak Z 1-20 Hz ground velocity (gather_amps.py) is
    log10 amp_ij = S_i + c_j,q + noise
with c_j,q a station term per station and quarter (absorbs gain / response changes: RCS reads ~30x high in 2020-22,
STAR ~1000x in 2022, RVC switches between two levels). Solved by alternating medians on clear arrivals (SNR >= 10 dB),
anchored each quarter to the mean term of the three stations whose noise level stayed flat 2010-2025 (UW.LON, UW.LO2,
UW.FMW). S_i is then the median of log10 amp - c over the event's stations with SNR >= 6 dB (at least 2). S is the
amplitude a typical station would record; it is not distance-corrected, so it is a consistent index as long as the
sources do not move far. Station-days in a QC bad span are left out.
Magnitude: S is calibrated to PNSN magnitudes with the PNSN earthquakes matched to catalog eq (median fit).
Completeness: per year, Mc = maximum of the S histogram (0.1 bins) + 0.2 (max-curvature, Wiemer & Wyss 2000), per class.
A size cut alone does not remove the network effect (above it su still rise 3.5x and eq 6x while PNSN M >= 1 is flat):
the catalog needs 3 detecting stations, and new stations supply the third. Counted therefore: events that >= 3 of the 4
old sites (RCS, RER, FMW, Longmire) detected, on days all 4 are usable, per such day, by size cut.

Positive controls (data/trends/controls.txt), all on the old-network counts: (1) seasonal cycle of su; (2) known
episodes: the June 2021 heat dome, the July 2025 earthquake swarm, the size of the ESEC Rainier events; (3) PNSN
earthquakes within 20 km with M >= 1 per day (independent of us), our eq per day, and the share of those PNSN eq the old
rule catches (its sensitivity drift).

  ~/miniconda3/envs/surface/bin/python src/trends/sizes.py
Out: /data/wsd01/ak287/trends/sizes.parquet (id, day, label, S, n_s, M), station_terms.csv;
     data/trends/sizes_summary.json, controls.txt
"""
import os, sys, json
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
OUT = "/data/wsd01/ak287/trends"
TR = os.path.join(REPO, "data", "trends")
BAD = os.path.join(REPO, "data", "station_qc", "bad_spans.csv")
ANCHOR = ["UW.LON", "UW.LO2", "UW.FMW"]
SNR_FIT, SNR_USE, MIN_STA = 10.0, 6.0, 2
CLS = ["su", "eq", "px"]
SITE = {"UW.RCS": "RCS", "UW.RER": "RER", "UW.FMW": "FMW", "UW.LO2": "LON", "UW.LON": "LON"}   # old sites
K_OLD = 3                                 # catalog_v2 needs 3 detecting stations; the old sites alone must supply them
MIN_FULL = 60                             # years with fewer days with all old sites usable get no rate
SEASON_CUT = -6.6                         # S cut for the seasonal and episode controls (M ~0.8)


def solve(A):
    """Station terms c (station, quarter) and event sizes from rows (id, station, q, la)."""
    S = A.groupby("id").la.median()
    for it in range(6):
        c = (A.la - A.id.map(S)).groupby([A.station, A.q], observed=True).median()
        ref = c[c.index.get_level_values(0).isin(ANCHOR)].groupby(level=1).mean()
        c = c - c.index.get_level_values(1).map(ref).fillna(0).to_numpy()
        cc = pd.Series(c.values, index=pd.MultiIndex.from_arrays([c.index.get_level_values(0), c.index.get_level_values(1)]))
        k = pd.MultiIndex.from_arrays([A.station, A.q])
        S = (A.la - cc.reindex(k).to_numpy()).groupby(A.id.values).median()
    return cc


def mc_maxc(s, lo=-9.5, hi=-3.0):
    h, e = np.histogram(s, bins=np.arange(lo, hi, 0.1))
    return float(e[np.argmax(h)] + 0.05 + 0.2) if h.sum() > 200 else np.nan


def main():
    A = pd.read_parquet(os.path.join(OUT, "amps.parquet"))
    L = pd.read_pickle("/data/wsd01/ak287/final/labels.pkl")[["id", "tref", "day", "label"]]
    L["t"] = pd.to_datetime(L.tref, utc=True, format="ISO8601").dt.tz_localize(None)
    A = A[(A.amp > 0) & np.isfinite(A.amp)].merge(L[["id", "t"]], on="id")
    A["station"] = A.station.astype(str)
    bad = np.zeros(len(A), bool)
    for b in pd.read_csv(BAD).itertuples():
        bad |= ((A.station == b.station) & (A.t >= pd.Timestamp(b.start)) & (A.t < pd.Timestamp(b.end))).to_numpy()
    A = A[~bad]
    A["q"] = A.t.dt.to_period("Q").astype(str)
    A["la"] = np.log10(A.amp.astype(np.float64))
    fit = A[A.snr_db >= SNR_FIT]
    fit = fit[fit.groupby("id").station.transform("size") >= 3]
    c = solve(fit[["id", "station", "q", "la"]])
    c.rename("c").reset_index().set_axis(["station", "quarter", "c"], axis=1).to_csv(os.path.join(OUT, "station_terms.csv"), index=False)
    U = A[A.snr_db >= SNR_USE]
    U = U.assign(c=c.reindex(pd.MultiIndex.from_arrays([U.station, U.q])).to_numpy()).dropna(subset=["c"])
    g = (U.la - U.c).groupby(U.id)
    E = pd.DataFrame(dict(S=g.median(), n_s=g.size())).reset_index().rename(columns={"index": "id"})
    E = E[E.n_s >= MIN_STA].merge(L[["id", "day", "label", "t"]], on="id")

    # magnitude calibration: PNSN eq matched to catalog eq
    m = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    m = m[(m.cls == "eq") & m.cat_id.notna() & m.mag.between(-1, 5)].merge(E, left_on="cat_id", right_on="id")
    # median (L1) line fit M = a + b S, by a grid over b
    bs = np.arange(0.5, 1.51, 0.01)
    cost = [np.abs(m.mag - b * m.S - np.median(m.mag - b * m.S)).mean() for b in bs]
    b = float(bs[int(np.argmin(cost))]); a = float(np.median(m.mag - b * m.S))
    E["M"] = (a + b * E.S).round(2)
    E.to_parquet(os.path.join(OUT, "sizes.parquet"), index=False)

    E["year"] = E.t.dt.year
    yrs = list(range(2010, 2026))
    mc = {c_: {y: mc_maxc(E.S[(E.label == c_) & (E.year == y)]) for y in yrs} for c_ in CLS}
    tomag = lambda s: round(a + b * s, 2)
    raw = {c_: {y: int(((L.label == c_) & (pd.to_datetime(L.day).dt.year == y)).sum()) for y in yrs} for c_ in CLS}

    # --- old-network rule: would the 2010 network alone have catalogued the event? -------------------------------
    # catalog_v2 needs 3 detecting stations; an event counts when >= 3 of the 4 old sites are among its detecting
    # stations, on days when all 4 are usable (LON / LO2 = one site). Rates are per such day.
    st = pd.read_csv(os.path.join(REPO, "data", "catalog_v2", "events.csv"), usecols=["event_id", "stations"])
    st["id"] = "v2_" + st.event_id.astype(str)
    st["n_old"] = st.stations.fillna("").map(lambda x: len({SITE[k] for k in x.split(",") if k in SITE}))
    E = E.merge(st[["id", "n_old"]], on="id", how="left").fillna({"n_old": 0})
    sd = pd.read_csv(os.path.join(TR, "station_days.csv"), parse_dates=["day"])
    sd["site"] = (sd.net + "." + sd.sta).map(SITE)
    nf = sd[sd.usable & sd.site.notna()].groupby("day").site.nunique()
    full = pd.DatetimeIndex(sorted(nf[nf == len(set(SITE.values()))].index))
    E["dayt"] = pd.to_datetime(E.day)
    O = E[(E.n_old >= K_OLD) & E.dayt.isin(full)]
    fdy = pd.Series(1, index=full).groupby(full.year).sum().reindex(yrs, fill_value=0)
    fdm = pd.Series(1, index=full).groupby(full.month).sum()
    ok_y = [y for y in yrs if fdy[y] >= MIN_FULL]
    rate = lambda x: {y: (round(float((x.year == y).sum() / fdy[y]), 3) if y in ok_y else None) for y in yrs}
    CUTS = [None, -6.85, -6.6, -6.35]
    old = {str(cu): {c_: rate(O[(O.label == c_) & (O.S >= (cu if cu is not None else -99))]) for c_ in CLS + ["all"]} for cu in CUTS}
    for cu in CUTS:
        old[str(cu)]["all"] = rate(O[O.S >= (cu if cu is not None else -99)])
    raw_rate = {c_: {y: round(raw[c_][y] / (366 if y % 4 == 0 else 365), 2) for y in yrs} for c_ in CLS}

    T = [f"Old-network rule: >= {K_OLD} of the 4 old sites (RCS, RER, FMW, Longmire) detected the event, on days all 4 are usable",
         f"usable years (>= {MIN_FULL} such days): {ok_y}\n", "events per day by size cut (S; M = %.2f + %.2f S)" % (a, b)]
    for cu in CUTS:
        T.append(f"  S >= {cu} (M {tomag(cu) if cu is not None else 'any'}): " + json.dumps({c_: old[str(cu)][c_] for c_ in ["all", "su", "eq"]}))
    T.append(f"raw catalog per day: " + json.dumps(raw_rate))
    # (1) seasonality
    su = O[(O.label == "su") & (O.S >= SEASON_CUT)]
    mon = (su.groupby(su.dayt.dt.month).size() / fdm).round(2)
    allsu = O[O.label == "su"]; mon_all = (allsu.groupby(allsu.dayt.dt.month).size() / fdm).round(2)
    T.append(f"\n(1) seasonal cycle, su per day by calendar month (old rule): S >= {SEASON_CUT}: {mon.tolist()}; any size: {mon_all.tolist()}")
    # (2) known episodes
    days = pd.date_range("2010-01-01", "2025-12-31")
    dsu = su.groupby("dayt").size().reindex(days, fill_value=0)
    hd = dsu["2021-06-20":"2021-07-06"]
    T.append("(2a) June 2021 heat dome, su above the cut per day: " + " ".join(f"{d:%m-%d}:{v}" for d, v in hd.items()) + f"  (June median {dsu['2021-06'].median():.1f})")
    eqo = O[(O.label == "eq") & (O.S >= SEASON_CUT)]
    meq = eqo.groupby(eqo.dayt.dt.to_period("M")).size().reindex(pd.period_range("2010-01", "2025-12", freq="M"), fill_value=0)
    T.append("(2b) eq above the cut per month, 2025: " + json.dumps({str(k): int(v) for k, v in meq["2025-01":"2025-12"].items()}))
    es = pd.read_csv(os.path.expanduser("~/surfcat/data/esec_loc/events.csv"))
    es = es[es.name.str.contains("Rainier", na=False)].copy()
    es["t0"] = pd.to_datetime(es.starttime, format="%Y_%m_%d %H%M%S")
    es = es[es.t0 >= "2010-01-01"]
    rows = []
    for r in es.itertuples():
        near = E[(E.t >= r.t0 - pd.Timedelta(60, "s")) & (E.t <= r.t0 + pd.Timedelta(180, "s"))].sort_values("S", ascending=False).head(1)
        rows.append(dict(date=f"{r.t0:%Y-%m-%d}", type=r.type, S=float(near.S.iloc[0]) if len(near) else None,
                         M=tomag(float(near.S.iloc[0])) if len(near) else None, label=near.label.iloc[0] if len(near) else None,
                         n_old=int(near.n_old.iloc[0]) if len(near) else None,
                         pct=round(float((E.S[E.year == r.t0.year] < near.S.iloc[0]).mean() * 100), 1) if len(near) else None))
    K = pd.DataFrame(rows)
    T.append("(2c) ESEC Rainier events since 2010: the largest catalog event within -60 .. +180 s\n" + K.to_string(index=False))
    # (3) earthquake control
    p = pd.read_csv("/data/wsd01/ak287/validate/matches_pnsn.csv", low_memory=False)
    p = p[(p.etype == "eq") & (p.dist <= 20) & (p.mag >= 1)].copy()
    p["dayt"] = pd.to_datetime(p.t, utc=True, format="ISO8601").dt.tz_localize(None).dt.normalize()
    p = p[p.dayt.isin(full)]
    p["year"] = p.dayt.dt.year
    p["n_old"] = p.cat_id.map(st.set_index("id").n_old).fillna(0)
    eqctl = [dict(year=y, pnsn=(round(float((p.year == y).sum() / fdy[y]), 3) if y in ok_y else None),
                  ours=old["-6.6"]["eq"][y], catch=(round(float((p[p.year == y].n_old >= K_OLD).mean()), 2) if y in ok_y and (p.year == y).any() else None)) for y in yrs]
    T.append("\n(3) earthquake control per year: PNSN M >= 1 within 20 km per day | our eq S >= -6.6 per day | share of those PNSN eq the old rule catches")
    T.append(pd.DataFrame(eqctl).set_index("year").T.to_string())
    T.append(f"\nsize -> magnitude: M = {a:.2f} + {b:.2f} S (median fit on {len(m)} PNSN eq; median |error| {np.median(np.abs(m.mag - a - b * m.S)):.2f})")
    T.append("max-curvature Mc per year (S), all-network catalog: " + json.dumps({c_: {y: (round(v, 2) if v == v else None) for y, v in mc[c_].items()} for c_ in ["su", "eq"]}))
    open(os.path.join(TR, "controls.txt"), "w").write("\n".join(T))
    json.dump(dict(a=a, b=b, n_cal=len(m), cuts=[c_ for c_ in CUTS], cut_M={str(c_): (tomag(c_) if c_ is not None else None) for c_ in CUTS},
                   old=old, raw_rate=raw_rate, ok_years=ok_y, full_days={y: int(fdy[y]) for y in yrs}, season_cut=SEASON_CUT, season_M=tomag(SEASON_CUT),
                   monthly_cut=mon.tolist(), monthly_all=mon_all.tolist(), heat=[(f"{d:%Y-%m-%d}", int(v)) for d, v in hd.items()],
                   heat_month_median=float(dsu["2021-06"].median()), eq_monthly={str(k): int(v) for k, v in meq.items()},
                   esec=K.to_dict("records"), eq_control=eqctl, mc={c_: {str(y): (v if v == v else None) for y, v in mc[c_].items()} for c_ in CLS},
                   cal=dict(S=m.S.round(3).tolist()[::3], M=m.mag.tolist()[::3]),
                   hist={c_: np.histogram(O.S[O.label == c_], bins=np.arange(-9.5, -3.0, 0.1))[0].tolist() for c_ in ["su", "eq"]},
                   hist_edges=np.arange(-9.5, -3.0, 0.1).round(2).tolist()),
              open(os.path.join(TR, "sizes_summary.json"), "w"), default=lambda o: None if o != o else (int(o) if isinstance(o, np.integer) else float(o)))
    print("\n".join(T))


if __name__ == "__main__":
    main()
