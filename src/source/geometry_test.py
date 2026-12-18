"""Is the low onset P of avalanches a source property or a geometry effect (front approaching the station)? (9 Dec 2026)

Literature (C115) explains emergent avalanche onsets mainly by the avalanche approaching the sensor. If so, low P should
be confined to stations the flow moves TOWARD (downslope of the source); stations behind (upslope) see the source receding,
so their onsets should be sharper. If low P is a source property (slow granular build-up), it shows at all stations.
Per event-station (PhaseNet P read first arrival to peak, pn_wide; station SNR >= 25 dB):
  downslope azimuth at the source = direction of -grad(elevation), DEM differenced over +-300 m
  c = cos(angle between source->station azimuth and downslope azimuth): +1 station straight ahead, -1 straight behind
Tests
  A  within-event: events with an 'ahead' (c > 0.5) and a 'behind' (c < -0.5) station: median P(ahead) - P(behind), and the
     same for log rise; sign test. Per class.
  B  within-event regression: P ~ c + log10 distance + event fixed effects (demeaned within event), per class; cluster
     bootstrap over events for the CI of the c coefficient.
  C  'behind'-only class comparison: P of avalanches vs falls using only behind / side stations (geometry cannot lower them).
Classes: references (snow avalanche, rock/ice fall, quakes) at their env_store locations; su by theory label (avalanche-like,
fall-like, mixed MM, quake-like as a no-motion control), well located only (loc_ok, spread < 1.5 km).
  ~/miniconda3/envs/surface/bin/python src/source/geometry_test.py
Out: W/audit/geometry/{pairs.parquet, result.json}
"""
import os, sys, json
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "subtype"))
import snow_location as SL
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/audit/geometry"; LAT0 = 46.85
REF = {"icequake": "quake", "summit LF": "quake", "rockfall": "fall", "ice fall": "fall", "snow avalanche": "avalanche"}


def downslope(lat, lon):
    Z = np.load(SL.DEM); from scipy.interpolate import RegularGridInterpolator
    f = RegularGridInterpolator((Z["lats"], Z["lons"]), Z["z"], bounds_error=False)
    dla = 300 / 111200; dlo = 300 / (111200 * np.cos(np.radians(LAT0)))
    gx = (f(np.c_[lat, lon + dlo]) - f(np.c_[lat, lon - dlo])) / 600; gy = (f(np.c_[lat + dla, lon]) - f(np.c_[lat - dla, lon])) / 600
    return np.degrees(np.arctan2(-gx, -gy)) % 360, np.hypot(gx, gy)          # azimuth (deg from N) of steepest descent, slope


def azimuth(lat1, lon1, lat2, lon2):
    return np.degrees(np.arctan2((lon2 - lon1) * np.cos(np.radians(LAT0)), lat2 - lat1)) % 360


def main():
    os.makedirs(O, exist_ok=True)
    import feasibility as FZ
    st = FZ.stations().drop_duplicates("ns")[["ns", "lat", "lon"]].rename(columns={"ns": "sta", "lat": "slat", "lon": "slon"})
    P = pd.concat([pd.read_parquet(f"{W}/audit/su3d/pn_wide_stations.parquet"), pd.read_parquet(f"{W}/audit/su_all/pn_wide_stations.parquet")]).drop_duplicates(["id", "sta"])
    P = P[P.snr_db >= 25]
    R = pd.read_csv(f"{W}/env_store/events.csv", usecols=["id", "group", "lat", "lon"]); R = R[R.group.isin(REF)].assign(cls=lambda d: d.group.map(REF), kind="ref")
    S = pd.read_parquet(f"{W}/audit/theory_labels/labels.parquet", columns=["id", "label"])
    C = pd.read_parquet(f"{W}/catalog_columns.parquet", columns=["id", "lat", "lon", "loc_ok", "loc_spread_km"])
    S = S.merge(C, on="id"); S = S[S.loc_ok.fillna(False).astype(bool) & (S.loc_spread_km < 1.5) & S.label.isin(["avalanche-like", "fall-like", "mass movement (mixed)", "quake-like"])]
    S = S.assign(cls="su " + S.label.str.replace(" movement (mixed)", "M mixed", regex=False), kind="su")[["id", "cls", "kind", "lat", "lon"]]
    Ev = pd.concat([R[["id", "cls", "kind", "lat", "lon"]], S]).dropna(subset=["lat"])
    Ev["down_az"], Ev["slope"] = downslope(Ev.lat.values, Ev.lon.values)
    D = P.merge(Ev, on="id").merge(st, on="sta")
    D["st_az"] = azimuth(D.lat, D.lon, D.slat, D.slon); D["c"] = np.cos(np.radians(D.st_az - D.down_az))
    D["ld"] = np.log10((111.2 * np.hypot(D.lat - D.slat, (D.lon - D.slon) * np.cos(np.radians(LAT0)))).clip(lower=0.2))
    D["lrise"] = np.log10((D.t_peak - D.t_first).clip(lower=0.3)); D = D[D.slope > 0.05]          # flat cells have no flow direction
    D.to_parquet(f"{O}/pairs.parquet", index=False)
    rng = np.random.default_rng(0); res = dict(n_pairs=D.groupby("cls").size().to_dict(), n_events=D.groupby("cls").id.nunique().to_dict())
    A, B, Cc = {}, {}, {}
    for c, d in D.groupby("cls"):
        ah = d[d.c > 0.5].groupby("id")[["p_wide", "lrise"]].median(); be = d[d.c < -0.5].groupby("id")[["p_wide", "lrise"]].median(); j = ah.index.intersection(be.index)
        if len(j) >= 3:
            dp = ah.loc[j, "p_wide"] - be.loc[j, "p_wide"]; dr = ah.loc[j, "lrise"] - be.loc[j, "lrise"]
            from scipy.stats import binomtest
            A[c] = dict(n_events=int(len(j)), dP_median=round(float(dp.median()), 3), share_ahead_lower=round(float((dp < 0).mean()), 3),
                        sign_p=float("%.3g" % binomtest(int((dp < 0).sum()), int((dp != 0).sum()), 0.5).pvalue), dlogrise_median=round(float(dr.median()), 3))
        m = d.groupby("id").filter(lambda g: len(g) >= 2).copy()
        if m.id.nunique() >= 5:
            for v in ("p_wide", "c", "ld"):
                m[v + "_w"] = m[v] - m.groupby("id")[v].transform("mean")
            X = m[["c_w", "ld_w"]].values; y = m.p_wide_w.values; beta = np.linalg.lstsq(X, y, rcond=None)[0]
            ids = m.id.unique(); bs = []
            for _ in range(1000):
                pick = rng.choice(ids, len(ids)); mm = pd.concat([m[m.id == i] for i in pick[:400]]) if len(ids) > 400 else pd.concat([m[m.id == i] for i in pick])
                bs.append(np.linalg.lstsq(mm[["c_w", "ld_w"]].values, mm.p_wide_w.values, rcond=None)[0][0])
            B[c] = dict(n_events=int(len(ids)), coef_c=round(float(beta[0]), 3), ci=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                        coef_logdist=round(float(beta[1]), 3))
        Cc[c] = dict(P_behind_or_side=round(float(d[d.c <= 0.5].p_wide.median()), 3), n_behind_or_side=int((d.c <= 0.5).sum()),
                     P_ahead=round(float(d[d.c > 0.5].p_wide.median()), 3), n_ahead=int((d.c > 0.5).sum()))
    res.update(A_within_event_ahead_minus_behind=A, B_within_event_regression=B, C_by_direction=Cc)
    from sklearn.metrics import roc_auc_score
    for side, q in (("behind_or_side", D.c <= 0.5), ("ahead", D.c > 0.5)):
        for a, b in (("fall", "avalanche"), ("su fall-like", "su avalanche-like")):
            e = D[q & D.cls.isin([a, b])].groupby(["id", "cls"]).p_wide.median().reset_index()
            if e.cls.nunique() == 2:
                res[f"auc_{a}_higher_P_{side}"] = [round(float(roc_auc_score(e.cls == a, e.p_wide)), 3), int((e.cls == a).sum()), int((e.cls == b).sum())]
    json.dump(res, open(f"{O}/result.json", "w"), indent=1, default=str); print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
