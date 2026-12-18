"""Station coherence and near-station P/S check for every catalog v3 event (12 Dec 2026, Wes feedback 11 Dec:
"one event per window, coherent stations only"; "check P and S at RCS / STAR / RCM"; WOW-like lone stations out).

env  (CPU) from the location envelopes already on disk (locate_v3/days/<day>/env.npz: vertical, 1-8 Hz, 5 Hz envelope,
     0.2 Hz lowpass, start-10 .. +190 s, stations with envelope SNR >= 5; events with >= 3 such stations only).
     Times are reduced by the moveout d / V from the catalog location (summit when there is none).
       onset   first sample above noise + 0.2 (peak - noise), as env_times; noise = 10th percentile
       T0      median reduced onset;  dt_on = reduced onset - T0
       corr    correlation of the station's reduced log-envelope with the median of the other stations, T0-10 .. T0+120;
               lag / corr_lag = best lag within +-40 s and the correlation there
       off     |lag| > OFF_S with corr_lag >= ODD_CORR: the same signal, shifted (causality: S at 3 km/s or a surface
               wave cannot be that late or early) -> wrong time, or the station is on another event
       odd     corr_lag < ODD_CORR: a different signal shape (a local transient, glitches, another event)
       multi   a second transient (peak >= MULTI_FRAC of the station peak, separated by a dip) whose reduced times agree
               within CLUSTER_S at >= MULTI_MIN stations and >= half of them, >= MULTI_GAP s from the main peak and
               within MULTI_WIN of it
     -> W/env/<year>.parquet (station rows) and W/env_events/<year>.parquet (event rows)
ps   (GPU) EQTransformer 'volpick' (picker_compare: S probability splits quake from fall, AUC 0.84) on UW.RCS, UW.STAR,
     UW.RCM: ZNE, station onset - 60 .. + 120 s, annotate; features as picker_compare._feat with t_first = the station's
     envelope onset (else the catalog onset) and t_peak = its envelope peak (else onset + 10 s).
     -> W/ps/<day>.csv
join  one row per event -> W/coherence.parquet, with flags qc_tested (>= 3 envelopes), qc_multi, qc_bad_sta (any off or odd
     station; list in bad_sta), qc_quake_like (s_near_max >= QUAKE_S)
  env:  ~/miniconda3/envs/surface/bin/python src/stations/coherence.py env [--days 2021-01-09,...] [--procs 16]
  ps:   PYTHONPATH=/data/wsd01/ak287/relabel/pylib ~/miniconda3/envs/seisbench-310/bin/python src/stations/coherence.py ps
        [--start 2010-01-01 --end 2026-01-02 | --days ...]
"""
import os, sys, glob, argparse, warnings
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "retrain")); sys.path.insert(0, os.path.join(HERE, "..", "locate"))
warnings.filterwarnings("ignore")

W = "/data/wsd01/ak287/coherence"
LOC = "/data/wsd01/ak287/locate_v3/days"
CAT = "/data/wsd01/ak287/catalog_v3/catalog_v3.csv"
SUMMIT = (46.8529, -121.7604)
V = 2.0                                     # km/s, moveout velocity (env_onset fits: ~1.5-2.5)
FS = 5.0
OFF_S, ODD_CORR = 10.0, 0.3
MULTI_FRAC, MULTI_GAP, CLUSTER_S, MULTI_MIN = 0.3, 15.0, 6.0, 3
MULTI_WIN = (-60.0, 90.0)                  # s from the main peak: inside the event's own record (a later catalog event is not 'multi')
NEAR = ["UW.RCS", "UW.STAR", "UW.RCM"]
PS_PRE, PS_POST = 60.0, 120.0


def coords():
    from pick_summit import STATIONS
    return STATIONS


def dist_km(la, lo, la2, lo2):
    return 111.2 * np.hypot(la - la2, (lo - lo2) * np.cos(np.radians(46.85)))


def catalog():
    c = pd.read_csv(CAT, usecols=["event_id", "onset_utc", "tier", "label", "n_sta", "lat", "lon", "M"])
    c["id"] = "v2_" + c.event_id.astype(str)
    return c


def transients(y, noise, pk):
    """Peak indices of separate transients >= MULTI_FRAC of the station peak (above noise), each separated from the
    next by a dip below half the smaller of the two."""
    from scipy.signal import find_peaks
    h = noise + MULTI_FRAC * (pk - noise)
    i, _ = find_peaks(y, height=h, distance=int(3 * FS))
    keep = []
    for j in i:
        if keep:
            a = keep[-1]
            dip = y[a:j + 1].min()
            if dip > noise + 0.5 * (min(y[a], y[j]) - noise):
                if y[j] > y[a]:
                    keep[-1] = j
                continue
        keep.append(j)
    return keep


def xcorr(a, b, maxlag=40.0):
    """(corr at zero lag, best lag in s (a later than b > 0), corr at best lag) of two log-envelopes on the same grid."""
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 50 or a[m].std() == 0 or b[m].std() == 0:
        return np.nan, np.nan, np.nan
    x = np.where(m, (a - a[m].mean()) / a[m].std(), 0.0); y = np.where(m, (b - b[m].mean()) / b[m].std(), 0.0)
    c0 = float(np.corrcoef(a[m], b[m])[0, 1])
    K = int(maxlag * FS); best = (c0, 0)
    for k in range(-K, K + 1, 2):
        if k > 0:
            xx, yy, mm = x[k:], y[:-k], m[k:] & m[:-k]
        elif k < 0:
            xx, yy, mm = x[:k], y[-k:], m[:k] & m[-k:]
        else:
            continue
        if mm.sum() < 50:
            continue
        c = float(np.sum(xx[mm] * yy[mm]) / np.sqrt(np.sum(xx[mm] ** 2) * np.sum(yy[mm] ** 2)))
        if c > best[0]:
            best = (c, k)
    return c0, best[1] / FS, best[0]


def one_event(eid, recs, la, lo, S):
    """recs: [(ns, off, data)] -> (station rows, event row)."""
    if not np.isfinite(la):
        la, lo = SUMMIT
    rows = []
    for ns, off, y in recs:
        y = y.astype(float); t = off + np.arange(len(y)) / FS
        noise = np.percentile(y, 10); k = int(np.argmax(y)); pk = y[k]
        if pk <= noise:
            continue
        on = t[np.flatnonzero(y[:k + 1] >= noise + 0.2 * (pk - noise))[0]]
        d = dist_km(la, lo, *S[ns][:2]) if ns in S else np.nan
        mv = d / V
        tr = [(t[j] - mv, (y[j] - noise) / (pk - noise)) for j in transients(y, noise, pk) if abs(j - k) > 3 * FS]
        rows.append(dict(id=eid, sta=ns, d_km=round(d, 2), t_on=round(on, 2), t_pk=round(t[k], 2), r_on=on - mv, r_pk=t[k] - mv,
                         pon=round(pk / max(noise, 1e-20), 1), tr=tr, t=t - mv, ly=np.log10(np.clip(y, noise * 0.5, None) / noise)))
    ev = dict(id=eid, n_env=len(rows))
    if len(rows) < 3:
        return [], ev
    T0 = float(np.median([r["r_on"] for r in rows]))
    g = np.arange(T0 - 10, T0 + 120, 1 / FS)
    L = np.array([np.interp(g, r["t"], r["ly"], left=np.nan, right=np.nan) for r in rows])
    for i, r in enumerate(rows):
        oth = np.nanmedian(np.delete(L, i, axis=0), axis=0)
        r["corr"], r["lag"], r["corr_lag"] = xcorr(L[i], oth)
        r["dt_on"] = r["r_on"] - T0
        r["off"] = bool(np.isfinite(r["lag"]) and abs(r["lag"]) > OFF_S and r["corr_lag"] >= ODD_CORR)
        r["odd"] = bool(np.isfinite(r["corr_lag"]) and r["corr_lag"] < ODD_CORR)
    # main transient per station = its highest; second-event candidates = the others, clustered across stations
    cand = sorted((tt, i, f) for i, r in enumerate(rows) for tt, f in r["tr"])
    main = float(np.median([r["r_pk"] for r in rows]))
    best = None
    for tt, _, _ in cand:
        grp = [(t2, i, f) for t2, i, f in cand if abs(t2 - tt) <= CLUSTER_S]
        sta = {i for _, i, _ in grp}
        tm = float(np.median([t2 for t2, _, _ in grp]))
        if (len(sta) >= max(MULTI_MIN, len(rows) / 2) and abs(tm - main) >= MULTI_GAP and MULTI_WIN[0] <= tm - main <= MULTI_WIN[1]
                and (best is None or len(sta) > best[0])):
            best = (len(sta), tm - main, float(np.median([f for _, _, f in grp])))
    # also: stations whose own main peak sits far from the network main peak (they peak on another event)
    far = [r["sta"] for r in rows if abs(r["r_pk"] - main) >= MULTI_GAP]
    bad = [r["sta"] for r in rows if r["off"] or r["odd"]]
    ev.update(T0=round(T0, 2), pk_dt=round(main - T0, 1), n_coh=len(rows) - len(bad), n_off=sum(r["off"] for r in rows), n_odd=sum(r["odd"] for r in rows),
              bad_sta=",".join(bad), corr_med=round(float(np.nanmedian([r["corr"] for r in rows])), 3),
              multi=best is not None, multi_n=best[0] if best else 0, multi_dt=round(best[1], 1) if best else np.nan,
              multi_frac=round(best[2], 2) if best else np.nan, n_peak_far=len(far), peak_far_sta=",".join(far))
    out = [{k: v for k, v in r.items() if k not in ("tr", "t", "ly")} for r in rows]
    return out, ev


def env_day(args):
    day, cat = args
    p = f"{LOC}/{day}/env.npz"
    if not os.path.exists(p):
        return [], []
    S = coords(); z = np.load(p)
    by = {}
    for k in z.files:
        eid, ns, off, _ = k.split("|")
        by.setdefault(eid, []).append((ns, float(off), z[k]))
    srows, erows = [], []
    for eid, recs in by.items():
        la, lo = cat.get(eid, (np.nan, np.nan))
        s, e = one_event(eid, recs, la, lo, S)
        srows += s; erows.append(e)
    return srows, erows


def env(a):
    from multiprocessing import Pool
    c = catalog(); loc = dict(zip(c.id, zip(c.lat, c.lon)))
    days = a.days.split(",") if a.days else sorted(os.listdir(LOC))
    os.makedirs(f"{W}/env", exist_ok=True); os.makedirs(f"{W}/env_events", exist_ok=True)
    for y in (["test"] if a.days else sorted({d[:4] for d in days})):
        dd = days if a.days else [d for d in days if d.startswith(y)]
        tag = y if not a.days else "test"
        if not a.days and os.path.exists(f"{W}/env_events/{tag}.parquet"):
            continue
        cy = {k: v for k, v in loc.items()}  # small enough to ship to workers
        with Pool(a.procs) as pool:
            res = pool.map(env_day, [(d, cy) for d in dd], chunksize=4)
        S = pd.DataFrame([r for s, _ in res for r in s]); E = pd.DataFrame([r for _, e in res for r in e])
        S.to_parquet(f"{W}/env/{tag}.parquet", index=False); E.to_parquet(f"{W}/env_events/{tag}.parquet", index=False)
        print(y, len(E), "events", len(S), "station rows", flush=True)
        if a.days:
            break
    print("ENV_DONE", flush=True)


def _stream3(st):
    import obspy
    out = obspy.Stream()
    band = next((b for b in ("HH", "BH", "EH") if len(st.select(channel=b + "Z"))), None)
    if band is None:
        return None
    s = st.select(channel=band + "?").copy().merge(fill_value=0)
    comps = {tr.stats.channel[-1]: tr for tr in s}
    z = comps.get("Z"); n = comps.get("N", comps.get("1")); e = comps.get("E", comps.get("2"))
    if z is None:
        return None
    for c, tr in (("Z", z), ("N", n if n is not None else z.copy()), ("E", e if e is not None else z.copy())):
        tr = tr.copy(); tr.stats.channel = "HH" + c
        if n is None or e is None:
            if c != "Z":
                tr.data = np.zeros_like(tr.data)
        out += tr
    out.detrend("demean")
    if out[0].stats.sampling_rate != 100.0:
        out.resample(100.0)
    return out, (n is not None and e is not None)


def _feat(ann, ref, tf, tp):
    """picker_compare._feat with times in s from ref (the catalog onset)."""
    out = dict(p_first=np.nan, p_wide=np.nan, s_wide=np.nan, s_max=np.nan, sp_s=np.nan, ps=np.nan, det=np.nan)
    g = {}
    for a in ann:
        g[a.stats.channel.split("_")[-1]] = (a.times() + (a.stats.starttime - ref), a.data)
    if "P" not in g or "S" not in g:
        return out
    (tP, P), (tS, S) = g["P"], g["S"]
    a = (tP >= tf - 3) & (tP <= tf + 5); b = (tP >= tf - 3) & (tP <= tp + 2)
    if not b.any():
        return out
    out["p_first"] = float(P[a].max()) if a.any() else np.nan
    i = np.argmax(np.where(b, P, -1)); out["p_wide"] = float(P[i]); tpk = tP[i]
    sw = (tS >= tf - 3) & (tS <= tp + 30); out["s_wide"] = float(S[sw].max()) if sw.any() else np.nan
    ms = (tS >= tpk + 0.5) & (tS <= tp + 30)
    if ms.any():
        j = np.argmax(np.where(ms, S, -1)); out["s_max"] = float(S[j]); out["sp_s"] = float(tS[j] - tpk); out["ps"] = min(out["p_wide"], out["s_max"])
    if "Detection" in g:
        tD, D = g["Detection"]; d = (tD >= tf - 3) & (tD <= tp + 2); out["det"] = float(D[d].max()) if d.any() else np.nan
    return out


def _cut(args):
    """One near station, one day: [(event index, ZNE stream, 3-comp?)] around each event's station onset."""
    import relabel_stream as R
    ns, day, evs = args
    raw = R.read_station(ns, day)
    out = []
    if not any(raw.values()):
        return ns, out
    for i, t0, tf in evs:
        ref = R.utc(t0)
        try:
            st = R.window(raw, ref + tf - PS_PRE, ref + tf + PS_POST)
            r = _stream3(st) if len(st) else None
            if r is not None and r[0][0].stats.npts > 60 * 100:
                out.append((i, r[0], r[1]))
        except Exception:
            pass
    return ns, out


def ps(a):
    import torch, seisbench.models as sbm, relabel_stream as R
    from multiprocessing import Pool
    os.makedirs(f"{W}/ps", exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = sbm.EQTransformer.from_pretrained("volpick").to(dev).eval()
    c = catalog(); c["day"] = c.onset_utc.str[:10]
    days = a.days.split(",") if a.days else list(pd.date_range(a.start, a.end, inclusive="left").strftime("%Y-%m-%d"))
    days = [d for d in days if not os.path.exists(f"{W}/ps/{d}.csv")]
    byday = {d: g for d, g in c[c.day.isin(days)].groupby("day")}
    pool = Pool(a.procs, R.init_worker, (__import__("multiprocessing").Semaphore(6),))

    def jobs(day):
        ev = byday.get(day)
        if ev is None:
            return None, None
        et = pd.read_csv(f"{LOC}/{day}/env_times.csv") if os.path.exists(f"{LOC}/{day}/env_times.csv") and os.path.getsize(f"{LOC}/{day}/env_times.csv") > 1 else pd.DataFrame(columns=["net", "sta", "t_env_onset", "t_env_peak", "id"])
        et["ns"] = et.net + "." + et.sta; et = et.set_index(["id", "ns"])
        ev = ev.reset_index(drop=True); J, T = [], {}
        for ns in NEAR:
            lst = []
            for i, r in ev.iterrows():
                tf, tp = (et.loc[(r.id, ns), ["t_env_onset", "t_env_peak"]].tolist() if (r.id, ns) in et.index else (0.0, 10.0))
                T[(i, ns)] = (float(tf), float(tp)); lst.append((i, r.onset_utc, float(tf)))
            J.append((ns, day, lst))
        return ev, (pool.map_async(_cut, J, chunksize=1), T)

    ahead = {}
    for k in range(min(2, len(days))):
        ahead[k] = jobs(days[k])
    for k, day in enumerate(days):
        ev, job = ahead.pop(k)
        if k + 2 < len(days):
            ahead[k + 2] = jobs(days[k + 2])
        rows = []
        if job is not None:
            res, T = job[0].get(), job[1]
            import obspy
            big, keys, j = obspy.Stream(), {}, 0
            for ns, lst in res:
                for i, st, three in lst:
                    code = f"X{j:04d}"; j += 1
                    for tr in st:
                        tr.stats.network, tr.stats.station, tr.stats.location = "XX", code, ""
                    keys[code] = (i, ns, three)
                    big += st
            if len(big):
                with torch.no_grad():
                    ann = m.annotate(big, batch_size=256)
                for code, (i, ns, three) in keys.items():
                    sub = ann.select(station=code)
                    tf, tp = T[(i, ns)]
                    rows.append(dict(id=ev.id[i], sta=ns, three_comp=three, t_first=tf, t_peak=tp,
                                     **_feat(sub, R.utc(ev.onset_utc[i]), tf, tp)))
        pd.DataFrame(rows, columns=["id", "sta", "three_comp", "t_first", "t_peak", "p_first", "p_wide", "s_wide", "s_max",
                                    "sp_s", "ps", "det"]).to_csv(f"{W}/ps/{day}.csv", index=False)
        print(day, len(rows), "event-stations", flush=True)
    print("PS_DONE", flush=True)


QUAKE_S = 0.7      # near-station S probability: PNSN eq <= 22 km 73% above, PNSN su 8% (216 validation days, 12 Dec)


def join(a):
    """One row per catalog v3 event: coherence (env) + near-station P/S (ps) + QC flags -> W/coherence.parquet."""
    c = catalog()[["id", "event_id", "onset_utc", "tier", "label", "n_sta", "M"]]
    E = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{W}/env_events/[12]*.parquet"))])
    P = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{W}/ps/*.csv")) if os.path.getsize(f) > 100])
    P = P.reset_index(drop=True)
    j = P.groupby("id").s_max.idxmax().dropna().astype(int)
    best = P.loc[j.values, ["id", "sta", "sp_s"]].rename(columns={"sta": "s_near_sta", "sp_s": "sp_near_s"})
    A = P.groupby("id").agg(n_near=("sta", "size"), n_near_3c=("three_comp", "sum"), s_near_max=("s_max", "max"),
                            s_near_med=("s_max", "median"), p_near_max=("p_wide", "max")).reset_index().merge(best, on="id", how="left")
    X = c.merge(E, on="id", how="left").merge(A, on="id", how="left")
    X["n_env"] = X.n_env.fillna(0).astype(int)
    X["qc_tested"] = X.n_env >= 3
    X["qc_multi"] = X.multi.fillna(False).astype(bool)
    X["qc_bad_sta"] = (X.n_off.fillna(0) + X.n_odd.fillna(0)) > 0
    X["qc_quake_like"] = X.s_near_max >= QUAKE_S
    X.to_parquet(f"{W}/coherence.parquet", index=False)
    print(len(X), "events;", X.qc_tested.mean().round(3), "tested")
    for k in ["tier", "label"]:
        print(X[X.qc_tested].groupby(k)[["qc_multi", "qc_bad_sta"]].mean().round(3).join(X.groupby(k).qc_quake_like.mean().round(3)).to_string())
    print("JOIN_DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--days"); ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default="2026-01-02"); ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    {"env": env, "ps": ps, "join": join}[a.cmd](a)
