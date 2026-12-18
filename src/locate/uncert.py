"""Location uncertainty of every method for the catalog locations locate.py wrote (stage 3b), one day at a time.

One recipe for every method: a station bootstrap. Each of BOOT draws resamples the stations a method used (with
replacement) and relocates with the same locator; the uncertainty is the distance of the relocations from the
published location (median = u50_km, 90th percentile = u90_km), as a4's boot_med_km / boot_90_km in locate.py.

  a4, analyst                 pick_loc on the same picks (associated stations resampled)
  env_onset, env_peak, env_centroid   time_loc on the same envelope times (the stations robust() kept resampled)
  amp_first, amp_max (+_snr2) the window locate.py chose (<method>_win, 6 Hz), its stations (SNR >= 2 for _snr2)
                              resampled and refitted (amploc_fast.fit_window); the window choice itself is held fixed
  enveloc                     XCOR on the distinct stations of each draw (stage xcor, enveloc env; duplicates would
                              cross-correlate a trace with itself); costly, so --boot_xcor draws
  onset_median, centroid_median   draw i = median of the member methods' draw i (a member without draws stays at its
                              location)
A bootstrap measures precision only: with 4-5 stations few draws differ from the original, and a location that
fits noise can be precise and wrong. calibrate checks the numbers against PNSN reference locations (PNSN su and px
matched to catalog su/px, validate_final.py matches_pnsn.csv): per method the true error, the bootstrap numbers,
coverage (share of events with error <= u90; 0.9 if calibrated) and k90 = 90th percentile of error / u90, the
factor that turns u90 into a calibrated 90% radius.

  ~/miniconda3/envs/enveloc/bin/python src/locate/uncert.py xcor --start ... --end ... [--ids ...]   (optional, first)
  OMP_NUM_THREADS=2 ~/miniconda3/envs/surface/bin/python src/locate/uncert.py boot --start ... --end ... [--ids ...]
  ~/miniconda3/envs/surface/bin/python src/locate/uncert.py calibrate
Out: days/<date>/xcor_boot.csv (id, draw, lat, lon), days/<date>/uncert.csv (id, <method>_u50_km, <method>_u90_km,
     <method>_nb = valid draws). Resumable: days with the output are skipped (--redo to recompute).
     uncert/ref_errors.csv (one row per reference event and method), uncert/calibration.csv, uncert/report.txt
"""
import os, sys, argparse, time, zlib
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
OUT = "/data/wsd01/ak287/locate"
BOOT = 50
GRID = ["a4", "analyst", "env_onset", "env_peak", "env_centroid"]
AMP = ["amp_first", "amp_max", "amp_first_snr2", "amp_max_snr2"]
COMBO = {"onset_median": ["a4", "analyst", "env_onset", "enveloc"],
         "centroid_median": ["env_peak", "env_centroid", "amp_max_snr2"]}
METHODS = GRID + ["enveloc"] + AMP + list(COMBO)
REF = "/data/wsd01/ak287/locate/uncert/ref_pnsn.csv"     # matches_pnsn.csv rows: PNSN su/px matched to catalog su/px
MIN_NB = 10                                               # fewer valid draws: no bootstrap number
PIN_KM, REF_KM = 0.1, 15.0     # PNSN puts 90% of su on a station (ledger C83): su refs that close to a station, or farther
                               # than REF_KM from the summit, cannot test a location; they are reported as su_pinned / su_far
KEEP, A_ = None, {}


def init(ids, redo, boot, boot_xcor):
    global KEEP
    KEEP = set(pd.read_csv(ids).id) if ids else None
    A_.update(redo=redo, boot=boot, boot_xcor=boot_xcor)


def _rows(d):
    """locations.csv of the day (only --ids events), or None when the day is not located yet."""
    f = os.path.join(d, "locations.csv")
    if not os.path.exists(f) or os.path.getsize(f) <= 1:
        return None
    loc = pd.read_csv(f)
    return loc[loc.id.isin(KEEP)] if KEEP is not None else loc


def xcor_day(d):
    import envmethods as E
    from xcor import STATIONS
    from obspy import Trace, Stream, UTCDateTime
    from obspy.core.util import AttribDict
    out = os.path.join(d, "xcor_boot.csv")
    loc = _rows(d)
    if loc is None or (os.path.exists(out) and not A_["redo"]) or not os.path.exists(os.path.join(d, "env.npz")):
        return None
    want = set(loc.id[loc.enveloc_lat.notna()]) if "enveloc_lat" in loc else set()
    z = np.load(os.path.join(d, "env.npz"))
    by = {}
    for k in z.files:
        eid, ns, off, _ = k.split("|")
        if eid in want:
            by.setdefault(eid, []).append((ns, float(off), z[k]))
    rows = []
    for eid, lst in by.items():
        lst = sorted(lst)
        rng = np.random.default_rng(zlib.crc32(eid.encode()))
        for i in range(A_["boot_xcor"]):
            k = np.unique(rng.choice(len(lst), len(lst), replace=True))
            if len(k) < 3:                                      # envelopes() keeps events with >= 3 traces
                continue
            st = Stream()
            for ns, off, data in (lst[j] for j in k):
                net, sta = ns.split(".")
                la, lo, el = STATIONS[ns]
                tr = Trace(data.astype(np.float64), header=dict(network=net, station=sta, channel="EHZ",
                                                                sampling_rate=E.FS_ENV, starttime=UTCDateTime(2000, 1, 1) + off))
                tr.stats.coordinates = AttribDict(latitude=la, longitude=lo, elevation=el)
                st += tr
            r = E.xcor(st)
            if r:
                rows.append(dict(id=eid, draw=i, lat=r[0], lon=r[1]))
    pd.DataFrame(rows, columns=["id", "draw", "lat", "lon"]).to_csv(out, index=False)
    return os.path.basename(d), len(by)


def boot_day(d):
    import locate as LO
    G = LO.setup()
    LC, A, L = G["LC"], G["A"], G["LC"].L
    out = os.path.join(d, "uncert.csv")
    loc = _rows(d)
    if loc is None or (os.path.exists(out) and not A_["redo"]):
        return None
    B = A_["boot"]
    T = pd.to_datetime(loc.set_index("id").tref, utc=True, format="ISO8601")
    rd = lambda f: pd.read_csv(os.path.join(d, f)) if os.path.exists(os.path.join(d, f)) and os.path.getsize(os.path.join(d, f)) > 1 else pd.DataFrame()
    cand, et, am, xb = rd("cand.csv"), rd("env_times.csv"), rd("amps.csv"), rd("xcor_boot.csv")
    sta = G["sta"]
    # the same station filtering as locate.one_day
    if len(cand):
        cand = cand[cand.id.isin(T.index)].assign(ns=lambda x: x.net + "." + x.sta)
        cand = LO.drop_bad(cand, cand.id.map(T)).merge(sta, on=["net", "sta"])
    if len(et):
        et = et[et.id.isin(T.index)].assign(ns=lambda x: x.net + "." + x.sta)
        et = LO.drop_bad(et, et.id.map(T)).merge(sta, on=["net", "sta"])
    if len(am):
        am = am[am.id.isin(T.index) & (am.freq == 6)].assign(ns=lambda x: x.nslc.str.split(".").str[:2].str.join("."))
        am = LO.drop_bad(am, am.id.map(T))
    cg = dict(list(cand.groupby("id"))) if len(cand) else {}
    eg = dict(list(et.groupby("id"))) if len(et) else {}
    ag = dict(list(am.groupby("id"))) if len(am) else {}
    xg = dict(list(xb.groupby("id"))) if len(xb) else {}
    km = lambda la, lo: np.stack(L.km_xy(np.asarray(la, float), np.asarray(lo, float), *LC.SUMMIT), -1).reshape(-1, 2)
    rows = []
    for r in loc.itertuples():
        rng = np.random.default_rng(zlib.crc32(r.id.encode()))
        row, draws = dict(id=r.id), {}
        if r.id in cg and pd.notna(getattr(r, "a4_lat", np.nan)):
            q = LC.pick_loc(cg[r.id], rng, boot=B)
            if q:
                draws["a4"] = q["boot_xy"]
        if pd.notna(getattr(r, "analyst_lat", np.nan)):
            p = G["an"][G["an"].orid == str(r.analyst_orid)].assign(ns=lambda x: x.net + "." + x.sta)
            p = LO.drop_bad(p, pd.Series(T[r.id], index=p.index)).merge(sta, on=["net", "sta"])
            q = LC.pick_loc(p.assign(t=(p.t - T[r.id]).dt.total_seconds(), best=True), rng, boot=B) if len(p) else None
            if q:
                draws["analyst"] = q["boot_xy"]
        if r.id in eg:
            g = eg[r.id]
            for m, col in [("env_onset", "t_env_onset"), ("env_peak", "t_env_peak"), ("env_centroid", "t_env_centroid")]:
                if pd.notna(getattr(r, f"{m}_lat", np.nan)):
                    q = LC.time_loc(g.assign(t=g[col]), rng, boot=B)
                    if q:
                        draws[m] = q["boot_xy"]
        if r.id in ag:
            g = ag[r.id]
            for m in AMP:
                if pd.isna(getattr(r, f"{m}_lat", np.nan)):
                    continue
                w = g[g.win == getattr(r, f"{m}_win")]
                w = (w[w.snr >= 2] if m.endswith("snr2") else w).drop_duplicates("nslc")
                xy = []
                for _ in range(B):
                    k = rng.choice(len(w), len(w), replace=True)
                    f = A.fit_window(w.nslc.values[k], w.amp.values[k], G["S"], 6)
                    if f and "latitude" in f:
                        xy.append((f["latitude"], f["longitude"]))
                draws[m] = km(*np.array(xy).T) if xy else np.empty((0, 2))
        if r.id in xg:
            e = xg[r.id].dropna(subset=["lat", "lon"])          # failed XCOR draws come back as NaN
            draws["enveloc"] = km(e.lat, e.lon) if len(e) else np.empty((0, 2))
        for m, xy in draws.items():
            c = km(getattr(r, f"{m}_lat"), getattr(r, f"{m}_lon"))[0]
            dist = np.hypot(*(xy - c).T)
            row.update({f"{m}_nb": len(dist)})
            if len(dist):
                row.update({f"{m}_u50_km": round(float(np.median(dist)), 3), f"{m}_u90_km": round(float(np.percentile(dist, 90)), 3)})
        for name, members in COMBO.items():
            if pd.isna(getattr(r, f"{name}_lat", np.nan)):
                continue
            pts = [m for m in members if pd.notna(getattr(r, f"{m}_lat", np.nan))]
            dr = [draws[m] if m in draws and len(draws[m]) else km(getattr(r, f"{m}_lat"), getattr(r, f"{m}_lon")) for m in pts]
            med = np.array([np.median([x[i % len(x)] for x in dr], axis=0) for i in range(B)])
            c = km(getattr(r, f"{name}_lat"), getattr(r, f"{name}_lon"))[0]
            dist = np.hypot(*(med - c).T)
            if not any(m in draws and len(draws[m]) for m in pts):   # no member has draws: no spread to report
                continue
            row.update({f"{name}_nb": B, f"{name}_n_drawn": int(sum(m in draws and len(draws[m]) > 0 for m in pts)),
                        f"{name}_u50_km": round(float(np.median(dist)), 3), f"{name}_u90_km": round(float(np.percentile(dist, 90)), 3)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out, index=False)
    return os.path.basename(d), len(rows)


def calibrate(out):
    import glob
    sys.path.insert(0, "/home/ak287/surfcat/scripts")
    from esec_locate import km_xy
    R = pd.read_csv(REF, low_memory=False)[["evid", "cls", "lat", "lon", "mag", "cat_id", "t0"]].rename(columns={"cat_id": "id"})
    days = sorted({str(t)[:10] for t in R.t0})
    L, U = [], []
    for d in days:
        for f, acc in [("locations.csv", L), ("uncert.csv", U)]:
            p = os.path.join(out, "days", d, f)
            if os.path.exists(p) and os.path.getsize(p) > 1:
                x = pd.read_csv(p)
                acc.append(x[x.id.isin(R.id)])
    L, U = pd.concat(L), pd.concat(U)
    D = R.merge(L, on="id").merge(U, on="id", how="left")
    rows = []
    for m in METHODS:
        if f"{m}_lat" not in D:
            continue
        g = D[D[f"{m}_lat"].notna()]
        x0, y0 = km_xy(g.lat.values, g.lon.values, 46.85194, -121.76009)
        x1, y1 = km_xy(g[f"{m}_lat"].values, g[f"{m}_lon"].values, 46.85194, -121.76009)
        n_sta = g[f"{m}_n_sta"] if f"{m}_n_sta" in g else g.get(f"{m}_n_methods", pd.Series(np.nan, index=g.index))
        rows.append(pd.DataFrame(dict(evid=g.evid, id=g.id, cls=g.cls, mag=g.mag, method=m, err_km=np.hypot(x1 - x0, y1 - y0),
                                      u50_km=g.get(f"{m}_u50_km"), u90_km=g.get(f"{m}_u90_km"), nb=g.get(f"{m}_nb"),
                                      n_sta=n_sta.values, gap_deg=g.get(f"{m}_gap_deg"))))
    E = pd.concat(rows, ignore_index=True)
    E.loc[E.nb < MIN_NB, ["u50_km", "u90_km"]] = np.nan
    from xcor import STATIONS
    sl, so = np.array([v[0] for v in STATIONS.values()]), np.array([v[1] for v in STATIONS.values()])
    rx, ry = km_xy(R.lat.values, R.lon.values, 46.85194, -121.76009)
    stx, sty = km_xy(sl, so, 46.85194, -121.76009)
    R["d_sta_km"] = np.hypot(rx[:, None] - stx, ry[:, None] - sty).min(1)
    R["d_summit_km"] = np.hypot(rx, ry)
    E = E.merge(R[["evid", "d_sta_km", "d_summit_km"]].drop_duplicates("evid"), on="evid", how="left")
    su = E.cls == "su"
    E.loc[su & (E.d_sta_km <= PIN_KM), "cls"] = "su_pinned"
    E.loc[su & (E.d_sta_km > PIN_KM) & (E.d_summit_km > REF_KM), "cls"] = "su_far"
    E.to_csv(os.path.join(out, "uncert", "ref_errors.csv"), index=False)

    def stats(g):
        b = g.dropna(subset=["u90_km"])
        r = b.err_km / b.u90_km.clip(lower=0.25)            # 0.25 km = half the grid step: no radius below it
        return pd.Series(dict(n=len(g), err50=g.err_km.median(), err90=g.err_km.quantile(0.9), n_boot=len(b),
                              u50=b.u50_km.median(), u90=b.u90_km.median(),
                              coverage90=(b.err_km <= b.u90_km).mean() if len(b) else np.nan,
                              k90=r.quantile(0.9) if len(b) else np.nan,
                              rho=b[["err_km", "u50_km"]].corr("spearman").iloc[0, 1] if len(b) > 10 else np.nan))
    C = E.groupby(["method", "cls"]).apply(stats).reset_index()
    C.to_csv(os.path.join(out, "uncert", "calibration.csv"), index=False)
    bins = pd.cut(E.n_sta, [3, 5, 7, 10, 15, 100], labels=["4-5", "6-7", "8-10", "11-15", ">15"])
    S = E[E.cls == "su"].assign(sta_bin=bins).groupby(["method", "sta_bin"], observed=True).apply(stats).reset_index()
    txt = ["Location uncertainty vs true error (PNSN su / px reference locations), per method and class (km)",
           f"su = PNSN su more than {PIN_KM} km from every station and within {REF_KM:.0f} km of the summit (the calibration used);",
           "su_pinned = su placed on a station by PNSN (not a source location); su_far = farther than that (ledger C83)",
           "err50/err90: true error percentiles; u50/u90: median bootstrap numbers; coverage90: share with err <= u90",
           "(0.9 = calibrated); k90: factor making k90 * u90 a calibrated 90% radius; rho: Spearman(err, u50)\n",
           C.round(2).to_string(index=False), "\n\nby number of stations (su with a real location)\n", S.round(2).to_string(index=False)]
    open(os.path.join(out, "uncert", "report.txt"), "w").write("\n".join(txt))
    print("\n".join(txt))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["xcor", "boot", "calibrate"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--ids", help="CSV with column id: only these events")
    ap.add_argument("--boot", type=int, default=BOOT)
    ap.add_argument("--boot_xcor", type=int, default=20)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    if a.stage == "calibrate":
        return calibrate(a.out)
    days = [os.path.join(a.out, "days", d) for d in pd.date_range(a.start, a.end, inclusive="left").strftime("%Y-%m-%d")]
    days = [d for d in days if os.path.exists(os.path.join(d, "locations.csv"))]
    if a.ids:                                   # only the days holding --ids events
        ev = set(pd.read_csv(a.ids).id)
        days = [d for d in days if not set(pd.read_csv(os.path.join(d, "locations.csv"), usecols=["id"]).id).isdisjoint(ev)]
    t = time.time()
    with Pool(a.procs, init, (a.ids, a.redo, a.boot, a.boot_xcor)) as p:
        for r in p.imap_unordered(xcor_day if a.stage == "xcor" else boot_day, days):
            if r:
                print(r[0], r[1], f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
