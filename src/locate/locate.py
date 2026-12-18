"""Every location of every catalog event extract.py and xcor.py prepared (stage 2), one day at a time.

Methods (surfcat's ESEC location test; validated in esec_check.py and amploc_fast_verify.py):
  onset group     a4        first-arrival picks of the surface-event picker, 3D grid search with association and
                            outlier removal, 200-sample station bootstrap (locators.pick_loc)
                  analyst   PNSN analyst su picks (su_picks.txt) of the PNSN su whose first pick is closest to the
                            event onset within -30 .. +60 s, same locator
                  env_onset envelope onsets, same grid search (locators.time_loc)
                  enveloc   env-loc XCOR (xcor.py)
  centroid group  env_peak, env_centroid   envelope peak / energy-centroid times, same grid search
                  amp_max_snr2  AmpLoc's strongest 6 Hz window, fitted only on stations with SNR >= 2 and only
                            where >= 5 such stations ('gate2' of surfcat esec_amploc_snr.py: 1.9 km median error on
                            ESEC against 2.6 km ungated; ungated AmpLoc locates noise for weak events)
  also            amp_first, amp_max          AmpLoc as run (no SNR gate): first located / strongest 6 Hz window
                  amp_first_snr2              first gated window
  combined        onset_median     coordinate-wise median of the onset group: surfcat's recommended location
                                   (docs/esec_loc2.html: 1.7 km median error on 42 ESEC events)
                  centroid_median  the same for the centroid group, a second estimate
Stations in bad_spans.csv (station_qc.py) are left out of every method for events in their spans.
Per method: lat, lon, n stations, misfit, azimuthal gap and its own uncertainty (bootstrap for picks; spread of the
methods around the median for the combinations).

    ~/miniconda3/envs/surface/bin/python src/locate/locate.py --out /data/wsd01/ak287/locate --start ... --end ...
Out: days/<date>/locations.csv (one row per event, columns <method>_lat, <method>_lon, ...),
     days/<date>/amploc_windows.csv (every located AmpLoc window at 3 and 6 Hz: the trajectory)
--ids: a CSV with column id to keep (extract.py --ids); default: every catalog event of the day.
"""
import os, sys, argparse, time
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
SU_PICKS = os.path.expanduser("~/surface_events/data/events/su_picks.txt")
BAD = os.path.join(HERE, "..", "..", "data", "station_qc", "bad_spans.csv")
RELABEL = os.environ.get("RELABEL_DAYS", "/data/wsd01/ak287/relabel/days")   # day events (id, tref) of the relabel run
ONSET = ["a4", "analyst", "env_onset", "enveloc"]
CENTROID = ["env_peak", "env_centroid", "amp_max_snr2"]
_G = {}
KEEP = None                                            # --ids: only these events
AMP_LEAD = 5.0                                         # dense AmpLoc grid: window 0 opens this long before the anchor envelope onset
AMP_ANCHOR = os.environ.get("AMP_ANCHOR", "min")       # anchor: "min" = earliest station onset, "loudest" = onset at the highest peak_over_noise
LOC_STATIONS = set(filter(None, os.environ.get("LOC_STATIONS", "").split(",")))   # net.sta to use; empty: all


def init(ids):
    global KEEP
    KEEP = set(pd.read_csv(ids).id) if ids else None


def setup():
    if not _G:
        import locators as LC, amploc_fast as A
        from pick_summit import STATIONS
        s = LC.stations()
        for ns, (la, lo, el) in STATIONS.items():                         # every station within 22 km
            n, st = ns.split(".")
            if not ((s.net == n) & (s.sta == st)).any():
                s = pd.concat([s, pd.DataFrame([dict(net=n, sta=st, lat=la, lon=lo, elev_m=el)])], ignore_index=True)
        sp = pd.read_csv(SU_PICKS, sep="|", skipinitialspace=True, dtype=str)
        sp.columns = [c.strip() for c in sp.columns]
        for c in sp.columns:
            sp[c] = sp[c].str.strip()
        sp["t"] = pd.to_datetime(sp.date, format="%Y/%m/%d %H:%M:%S", errors="coerce", utc=True)
        sp = sp.dropna(subset=["t"]).sort_values("t").drop_duplicates(["orid", "sta"])
        _G.update(LC=LC, A=A, S=A.AmpLocSetup(), sta=s, an=sp, first=sp.groupby("orid").t.min().sort_values(),
                  bad=pd.read_csv(BAD))
    return _G


def drop_bad(df, ev_t, col="ns"):
    """Rows (one per event-station, ev_t = event time per row) of stations inside a bad span."""
    bad = np.zeros(len(df), bool)
    for r in _G["bad"].itertuples():
        bad |= ((df[col] == r.station) & (ev_t >= pd.Timestamp(r.start, tz="UTC")) & (ev_t < pd.Timestamp(r.end, tz="UTC"))).to_numpy()
    return df[~bad]


def one_day(d):
    G = setup()
    LC, A = G["LC"], G["A"]
    day = os.path.basename(d)
    if os.path.exists(os.path.join(d, "locations.csv")) or not os.path.exists(os.path.join(d, "xcor.csv")):
        return None
    ev = pd.read_csv(os.path.join(RELABEL, day, "events.csv"))[["id", "tref"]]
    if KEEP is not None:
        ev = ev[ev.id.isin(KEEP)].reset_index(drop=True)
    ev["t"] = pd.to_datetime(ev.tref, utc=True, format="ISO8601")
    T = ev.set_index("id").t
    rd = lambda f: pd.read_csv(os.path.join(d, f)) if os.path.getsize(os.path.join(d, f)) > 1 else pd.DataFrame()
    cand, et, xc, am = rd("cand.csv"), rd("env_times.csv"), rd("xcor.csv"), rd("amps.csv")
    sta = G["sta"]
    if len(cand):
        cand["ns"] = cand.net + "." + cand.sta
        cand = drop_bad(cand, cand.id.map(T)).merge(sta, on=["net", "sta"])
    if len(et):
        et["ns"] = et.net + "." + et.sta
        et = drop_bad(et, et.id.map(T)).merge(sta, on=["net", "sta"])
    if len(am):
        am["ns"] = am.nslc.str.split(".").str[:2].str.join(".")
        am = drop_bad(am, am.id.map(T))
    if LOC_STATIONS:
        cand, et, am = [x[x.ns.isin(LOC_STATIONS)] if len(x) else x for x in (cand, et, am)]
    rng = np.random.default_rng(0)
    rows, wins = [], []
    cg = dict(list(cand.groupby("id"))) if len(cand) else {}
    eg = dict(list(et.groupby("id"))) if len(et) else {}
    ag = dict(list(am.groupby("id"))) if len(am) else {}
    xg = xc.set_index("id") if len(xc) else pd.DataFrame()
    for r in ev.itertuples():
        row = dict(id=r.id, tref=r.tref)
        loc = {}

        def put(m, res, keys=("n_sta", "misfit_s", "gap_deg", "boot_med_km", "boot_90_km", "v_kms")):
            if res:
                loc[m] = (res["lat"], res["lon"])
                row.update({f"{m}_lat": round(res["lat"], 5), f"{m}_lon": round(res["lon"], 5)})
                row.update({f"{m}_{k}": (round(res[k], 3) if isinstance(res[k], float) else res[k]) for k in keys if k in res})
        if r.id in cg:
            put("a4", LC.pick_loc(cg[r.id], rng))
        # analyst: the PNSN su whose first pick is closest to the onset, within -30 .. +60 s
        f = G["first"]
        m = f[(f >= r.t - pd.Timedelta(30, "s")) & (f <= r.t + pd.Timedelta(60, "s"))]
        if len(m):
            orid = (m - r.t).abs().idxmin()
            p = G["an"][G["an"].orid == orid].assign(ns=lambda x: x.net + "." + x.sta)
            p = drop_bad(p, pd.Series(r.t, index=p.index)).merge(sta, on=["net", "sta"])
            if len(p):
                row["analyst_orid"] = orid
                put("analyst", LC.pick_loc(p.assign(t=(p.t - r.t).dt.total_seconds(), best=True), rng))
        if r.id in eg:
            g = eg[r.id]
            for m_, col in [("env_onset", "t_env_onset"), ("env_peak", "t_env_peak"), ("env_centroid", "t_env_centroid")]:
                put(m_, LC.time_loc(g.assign(t=g[col])))
        if len(xg) and r.id in xg.index and np.isfinite(xg.loc[r.id, "lat"]):
            q = xg.loc[r.id]
            loc["enveloc"] = (q.lat, q.lon)
            row.update(enveloc_lat=round(q.lat, 5), enveloc_lon=round(q.lon, 5), enveloc_n_sta=int(q.n))
        if r.id in ag:
            g = ag[r.id]
            if "off" in g:                                 # dense grid (extract.py AMP_GRID=dense): 8 windows from the
                g = g.dropna(subset=["off"])               # measured onset - 5 s, as AmpLoc's 8 x 15 s from its start
                e_ = eg[r.id] if r.id in eg else None
                on = 0.0 if e_ is None else (e_.loc[e_.peak_over_noise.idxmax(), "t_env_onset"] if AMP_ANCHOR == "loudest" else e_.t_env_onset.min())
                w0 = int(np.clip(np.floor((on - AMP_LEAD) / 5) * 5, -40, 10))
                g = g[g.off.isin([w0 + 15 * k for k in range(8)])].copy()
                g["win"] = ((g.off - w0) // 15).astype(int)
                row["amp_w0_s"] = w0
            g = g.assign(win_start=lambda x: x.win)
            n2 = g[g.snr >= 2].groupby(["win", "freq"]).size()
            for tag, gg in [("", g), ("_snr2", g[g.snr >= 2])]:
                lw = A.locate_windows(gg, G["S"]) if len(gg) else pd.DataFrame()
                if not (len(lw) and "latitude" in lw):
                    continue
                lw = lw.dropna(subset=["latitude"])
                if tag:
                    lw = lw[lw.n_sta >= 5]
                if not len(lw):
                    continue
                lw["n_snr2"] = [int(n2.get((w, f), 0)) for w, f in zip(lw.win, lw.freq)]
                wins.append(lw.assign(id=r.id, gated=bool(tag))[["id", "gated", "win", "freq", "latitude", "longitude", "depth",
                                                                 "misfit", "amplitude", "n_sta", "n_snr2", "gap"]])
                fs = A.pick_first_strongest(lw, freq=6)
                if len(fs):
                    s = fs.iloc[0]
                    for k, pre in [("amp_first" + tag, "first"), ("amp_max" + tag, "strongest")]:
                        loc[k] = (s[f"{pre}_lat"], s[f"{pre}_lon"])
                        w = lw[(lw.freq == 6) & (lw.win == s[f"{pre}_win"])].iloc[0]
                        row.update({f"{k}_lat": round(s[f"{pre}_lat"], 5), f"{k}_lon": round(s[f"{pre}_lon"], 5),
                                    f"{k}_depth_km": s[f"{pre}_depth"], f"{k}_misfit": round(s[f"{pre}_misfit"], 4),
                                    f"{k}_win": int(s[f"{pre}_win"]), f"{k}_n_sta": int(w.n_sta), f"{k}_n_snr2": int(w.n_snr2),
                                    f"{k}_gap_deg": round(w.gap, 1)})
        for name, grp in [("onset_median", ONSET), ("centroid_median", CENTROID)]:
            mm = LC.median_loc([loc[k] for k in grp if k in loc])
            if mm:
                row.update({f"{name}_lat": round(mm[0], 5), f"{name}_lon": round(mm[1], 5), f"{name}_n_methods": mm[2],
                            f"{name}_spread_km": round(mm[3], 3), f"{name}_methods": " ".join(k for k in grp if k in loc)})
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(d, "locations.csv"), index=False)
    (pd.concat(wins) if wins else pd.DataFrame()).to_csv(os.path.join(d, "amploc_windows.csv"), index=False)
    return day, len(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/wsd01/ak287/locate")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--ids", help="CSV with column id: only these events (e.g. the su and px)")
    a = ap.parse_args()
    days = [os.path.join(a.out, "days", d) for d in pd.date_range(a.start, a.end, inclusive="left").strftime("%Y-%m-%d")]
    t = time.time()
    with Pool(a.procs, init, (a.ids,)) as p:
        for r in p.imap_unordered(one_day, [d for d in days if os.path.exists(os.path.join(d, "DONE"))]):
            if r:
                print(r[0], r[1], f"{time.time() - t:.0f} s", flush=True)


if __name__ == "__main__":
    main()
