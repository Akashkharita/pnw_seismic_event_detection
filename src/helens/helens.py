"""Precursors of big surface events at Mount St Helens: the Rainier test (src/precursors) repeated at a second volcano.

Only what the test needs is processed (option B): the days from PRE days before to 1 day after each big event.
Small events: v13 run as a detector (daily_detection_gpu.py --weights v13 --velocity) on the five stations that ran
around the crater for the whole of 2010-2025 (CORE), the best channel family of each day (HH > BH > EH); an event =
detections at >= MIN_STA core stations whose peak times lie within COINC s, labelled su when most of its detections
are su. Like the Rainier RCS + LO2 count, this is a fixed-station count of events near the crater.

Steps
  targets  big events: ESEC (USGS, Allstadt et al.) within 10 km of the crater since 2010, the St Helens sheet of the
           surface-flow log (data/helens/helens_flow_log.csv), and the N_BIG PNSN analyst surface events with the most
           arrivals (a size proxy; PNSN su carry no magnitude), at least 3 days apart. -> data/helens/targets.csv
  lists    per-day station lists for the detector, only on the needed days -> W/lists/<tag>/stations_<day>.json
  prefetch downloads the needed station-days after the pnwstore years from IRIS into the shared IRIS cache, one at a
           time and waiting out rate limits (8 parallel requests in the first run were refused); run it detached
  detect   writes W/run_detect.sh (run it detached; resumable through the detector's run log)
  events   coincidence events from the detections -> W/events.parquet
  stack    precursor ratios as at Rainier: window before (1 h, 6 h, 24 h, 7 d, ending 2 min before) / background
           (days BG before), stacked per type; null = random times drawn inside the processed background windows
           (same season, no target within 3 days); isolated = no other big event in the 7 days before; size cuts on
           the event SNR. -> data/helens/stack.json, stack.txt
  storm    is a rise storm-driven? for isolated targets, SNR >= 6: the same ratios for non-su events (noise, eq, px),
           the su rise divided by the non-su rise, each with the 95% of random times (as in stack), and the share of su
           seen by only MIN_STA stations (weak events) in the 6 h before vs the background
           -> data/helens/storm.json, storm.txt

  ~/miniconda3/envs/surface/bin/python src/helens/helens.py targets|lists|detect|events|stack
"""
import os, sys, glob, json, time, argparse, urllib.request
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")
OUT = os.path.join(REPO, "data", "helens")
W = "/data/wsd01/ak287/helens"
CRATER = (46.1912, -122.1944)
CORE = ["CC.SEP", "CC.SUG", "UW.HSR", "UW.EDM", "UW.SHW"]
FAMILY = ["HH", "BH", "EH"]
PRE, BG = 46, (-15.0, -1.0)             # processed days before each target; background window (days)
N_BIG, MIN_STA, COINC = 120, 2, 20.0
WINDOWS = {"1 h": 1 / 24, "6 h": 0.25, "24 h": 1.0, "7 d": 7.0}
GAP = 120 / 86400
SNR_CUTS = [0, 3, 6]
N_NULL = 2000
RNG = np.random.default_rng(0)
DROP = ("helicopter", "blast", "plane", "not a volcanic")


def km(lat, lon, la0=CRATER[0], lo0=CRATER[1]):
    return np.hypot((np.asarray(lat, float) - la0) * 111.2, (np.asarray(lon, float) - lo0) * 111.2 * np.cos(np.radians(la0)))


def kind(text):
    t = str(text).lower()
    for k, keys in [("debris flow / lahar", ("debris flow", "debris slide", "outburst", "toutle", "lahar")),
                    ("rock fall", ("rockfall", "rock fall")), ("avalanche", ("avalanche", "avlanche", "wet slide"))]:
        if any(s in t for s in keys):
            return k
    return "unknown"


def targets():
    os.makedirs(OUT, exist_ok=True)
    T = []
    e = pd.read_csv(os.path.expanduser("~/surfcat/data/esec_loc/events.csv"))
    e = e[km(e.latitude, e.longitude) < 10]
    for r in e.itertuples():
        t = pd.to_datetime(r.starttime, format="%Y_%m_%d %H%M%S", utc=True)
        if t.year >= 2010:
            T.append(dict(src="ESEC", t0=t, kind=kind(r.type), note=f"{r.type}; {r.name}"))
    f = pd.read_csv(os.path.join(OUT, "helens_flow_log.csv"))
    for r in f.itertuples():
        if not isinstance(r.t_start, str) or any(k in str(r.remarks).lower() for k in DROP):
            continue
        T.append(dict(src="flow log", t0=pd.Timestamp(r.t_start, tz="UTC"), kind=kind(r.remarks), note=str(r.remarks)[:140]))
    T = pd.DataFrame(T).sort_values(["src", "t0"]).reset_index(drop=True)
    keep = []
    for i, r in T.iterrows():                                   # one target per real event: ESEC first, then the log
        if all(abs((r.t0 - T.t0[j]).total_seconds()) > 1800 for j in keep):
            keep.append(i)
    T = T.loc[keep]
    p = pd.read_csv(os.path.join(REPO, "data", "px_su_2010_to_22_APR_2026.csv"), usecols=["evid", "etype", "orig_time_true", "lat", "lon"])
    p = p[(p.etype == "su") & (km(p.lat, p.lon) < 8)]
    n = p.groupby("evid").size().rename("n_arr")
    p = p.drop_duplicates("evid").join(n, on="evid").sort_values("n_arr", ascending=False)
    p["t0"] = pd.to_datetime(p.orig_time_true, utc=True, format="ISO8601")
    p = p[(p.t0 >= pd.Timestamp("2010-02-15", tz="UTC")) & (p.t0 < pd.Timestamp("2026-01-01", tz="UTC"))]
    taken = list(T.t0.astype("int64") / 1e9)
    big = []
    for r in p.itertuples():
        x = r.t0.timestamp()
        if all(abs(x - y) > 3 * 86400 for y in taken):
            big.append(dict(src="PNSN largest su", t0=r.t0, kind="largest PNSN su", note=f"PNSN {r.evid}, {r.n_arr} arrivals"))
            taken.append(x)
        if len(big) >= N_BIG:
            break
    T = pd.concat([T, pd.DataFrame(big)], ignore_index=True).sort_values("t0").reset_index(drop=True)
    T = T[(T.t0 >= pd.Timestamp("2010-02-15", tz="UTC")) & (T.t0 < pd.Timestamp("2026-01-01", tz="UTC"))]
    T.to_csv(os.path.join(OUT, "targets.csv"), index=False)
    print(T.groupby(["src", "kind"]).size().to_string())


def epochs():
    """Channel epochs of the core stations from the EarthScope FDSN station service (Z channels)."""
    f = os.path.join(W, "epochs.csv")
    if not os.path.exists(f):
        rows = []
        for s in CORE:
            net, sta = s.split(".")
            u = (f"https://service.earthscope.org/fdsnws/station/1/query?network={net}&station={sta}&channel=HHZ,BHZ,EHZ"
                 "&level=channel&format=text")
            for line in urllib.request.urlopen(u, timeout=60).read().decode().splitlines()[1:]:
                x = line.split("|")
                rows.append(dict(net=x[0], sta=x[1], chn=x[3][:2], start=x[15], end=x[16] or "2100-01-01T00:00:00"))
        pd.DataFrame(rows).to_csv(f, index=False)
    E = pd.read_csv(f)
    E["start"], E["end"] = pd.to_datetime(E.start, utc=True, format="ISO8601"), pd.to_datetime(E.end, utc=True, format="ISO8601")
    return E


def days_needed():
    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    d = set()
    for t in pd.to_datetime(T.t0, utc=True, format="ISO8601"):
        d |= set(pd.date_range((t - pd.Timedelta(days=PRE)).floor("D"), (t + pd.Timedelta(days=1)).floor("D"), freq="D"))
    return sorted(d)


def lists():
    E = epochs()
    days = days_needed()
    n = 0
    for d in days:
        st = []
        for s in CORE:
            net, sta = s.split(".")
            x = E[(E.net == net) & (E.sta == sta) & (E.start <= d + pd.Timedelta(hours=12)) & (E.end > d + pd.Timedelta(hours=12))]
            fam = [f for f in FAMILY if f in set(x.chn)]
            if fam:
                st.append(dict(net=net, sta=sta, chn=fam[0]))
        tag = f"{d:%Y%m%d}_0000_{d:%Y%m%d}_2359"
        os.makedirs(os.path.join(W, "lists", tag), exist_ok=True)
        json.dump(st, open(os.path.join(W, "lists", tag, f"stations_{d:%Y%m%d}_0000.json"), "w"), indent=1)
        n += len(st)
    print(f"days {len(days)} ({days[0]:%Y-%m-%d} .. {days[-1]:%Y-%m-%d}), station-days {n}")


def prefetch():
    sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
    import threading
    from obspy import UTCDateTime
    import relabel_stream as rs
    rs.IRIS_LOCK = threading.Semaphore(1)
    L = pd.read_csv(os.path.join(W, "det", "run_log.csv"), dtype=str)
    done = set(zip(L.tag.str[:8], L.net, L.sta))                 # already processed by the detector
    todo = []
    for d in days_needed():
        if d.year <= 2022:
            continue
        for f in glob.glob(os.path.join(W, "lists", f"{d:%Y%m%d}_*", "*.json")):
            todo += [(s["net"], s["sta"], d) for s in json.load(open(f)) if (f"{d:%Y%m%d}", s["net"], s["sta"]) not in done]
    print(f"station-days to fetch: {len(todo)}", flush=True)
    t = time.time()
    for i, (net, sta, d) in enumerate(todo):
        b = rs.iris_day(net, sta, UTCDateTime(d.strftime("%Y-%m-%d")))
        if i % 50 == 0:
            print(f"[{i}/{len(todo)}] {time.time() - t:.0f}s {net}.{sta} {d:%Y-%m-%d} {len(b)} bytes", flush=True)
    print("PREFETCH_DONE", flush=True)


def detect():
    days = days_needed()
    sh = os.path.join(W, "run_detect.sh")
    open(sh, "w").write(f"""#!/bin/bash
# v13 as a detector on the St Helens core stations, only on the needed days (station lists in {W}/lists). Resumable.
cd {os.path.abspath(os.path.join(REPO, 'src'))}
~/miniconda3/envs/surface/bin/python daily_detection_gpu.py --start {days[0]:%Y-%m-%d} --end {days[-1]:%Y-%m-%d} --out {W}/det \\
  --station_lists {W}/lists --weights ../models/quakexnet_v13/best.pt --velocity --io_threads 8 \\
  --iris_cache /data/wsd01/ak287/iris_cache
echo DETECT_DONE
""")
    os.chmod(sh, 0o755)
    print(sh)


def events():
    fs = sorted(glob.glob(os.path.join(W, "det", "*", "*_events.csv")))
    D = pd.concat([pd.read_csv(f, usecols=["station", "network", "class", "max_prob", "peak_time", "snr"]) for f in fs if os.path.getsize(f) > 100],
                  ignore_index=True)
    D["ns"] = D.network + "." + D.station
    D = D[D.ns.isin(CORE)]
    D["tp"] = pd.to_datetime(D.peak_time, utc=True).astype("int64") / 1e9
    D = D.sort_values("tp").reset_index(drop=True)
    # greedy grouping: a new event starts when the next peak is more than COINC s after the event's first peak
    gid, start, g = np.zeros(len(D), int), -1e18, -1
    for i, t in enumerate(D.tp.to_numpy()):
        if t - start > COINC:
            g += 1; start = t
        gid[i] = g
    D["g"] = gid
    G = D.groupby("g").agg(t=("tp", "median"), n_sta=("ns", "nunique"), n_su=("class", lambda c: (c == "su").sum()),
                           n=("class", "size"), snr=("snr", "max"), stations=("ns", lambda s: ",".join(sorted(set(s)))))
    G = G[G.n_sta >= MIN_STA].copy()
    G["label"] = np.where(G.n_su * 2 > G.n, "su", "other")
    G.to_parquet(os.path.join(W, "events.parquet"))
    print(f"detections {len(D)}; events with >= {MIN_STA} core stations {len(G)}; su {(G.label == 'su').mean():.0%}")


def stack():
    G = pd.read_parquet(os.path.join(W, "events.parquet"))
    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    T["t0"] = pd.to_datetime(T.t0, utc=True, format="ISO8601")
    t0s = T.t0.astype("int64").to_numpy() / 1e9
    # tie each target to the largest coincidence event within 2 min (15 min for flows) so the event itself is excluded
    Gt = G.t.to_numpy()
    for i, (t, k) in enumerate(zip(t0s, T.kind)):
        w = 900 if k == "debris flow / lahar" else 120
        a, b = np.searchsorted(Gt, [t - 120, t + w])
        if b > a:
            t0s[i] = Gt[a + int(np.argmax(G.snr.to_numpy()[a:b]))]
    iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])
    # processed coverage: days with detections at >= MIN_STA core stations (run log)
    L = pd.read_csv(os.path.join(W, "det", "run_log.csv"), dtype=str)
    L = L[L.status == "ok"]
    ok_days = L.groupby("tag").sta.nunique()
    ok_days = set(pd.to_datetime(ok_days[ok_days >= MIN_STA].index.str[:8]).tz_localize("UTC").astype("int64") // 10 ** 9 // 86400)
    res, lines = {}, []
    for cut in SNR_CUTS:
        S = G[(G.label == "su") & (G.snr >= cut)]
        tt = S.t.to_numpy()

        def parts(t0):
            d0 = int(t0 // 86400)
            if not all((d0 + k) in ok_days for k in range(int(BG[0]), 1)):
                return None                               # need every background and window day processed
            bg = (np.searchsorted(tt, t0 + BG[1] * 86400) - np.searchsorted(tt, t0 + BG[0] * 86400)) / (BG[1] - BG[0])
            return {w: (int(np.searchsorted(tt, t0 - GAP * 86400) - np.searchsorted(tt, t0 - d * 86400)), bg * d) for w, d in WINDOWS.items()}
        obs = [parts(t) for t in t0s]
        null, tries = [], 0
        while len(null) < N_NULL and tries < 50 * N_NULL:
            tries += 1
            j = RNG.integers(0, len(t0s))
            x = t0s[j] - RNG.uniform(4, PRE - (BG[1] - BG[0]) - 16) * 86400
            if np.all(np.abs(t0s - x) > 3 * 86400):
                o = parts(x)
                if o:
                    null.append(o)
        res[str(cut)] = {}
        lines.append(f"\nsu events at >= {MIN_STA} crater stations, SNR >= {cut}: window before / days {BG[0]:.0f}..{BG[1]:.0f} [random 95%] (n targets)")
        for sub, sm in [("all", np.ones(len(T), bool)), ("isolated", iso)]:
            for grp in ["all targets"] + sorted(T.kind.unique()):
                sel = sm & ((T.kind == grp).to_numpy() if grp != "all targets" else True)
                oo = [o for o, s in zip(obs, sel) if s and o]
                if len(oo) < 3:
                    continue
                r = res[str(cut)][f"{sub}|{grp}"] = {"n": len(oo)}
                txt = []
                for w in WINDOWS:
                    n, e = sum(o[w][0] for o in oo), sum(o[w][1] for o in oo)
                    nv = np.array([o[w] for o in null])
                    dr = nv[RNG.integers(0, len(nv), (2000, len(oo)))].sum(1)
                    q = float(np.quantile(dr[:, 0] / np.maximum(dr[:, 1], 1e-9), .95))
                    r[w] = dict(n=n, expected=round(e, 1), ratio=round(n / e, 2) if e else None, random_95=round(q, 2))
                    txt.append(f"{w} x{r[w]['ratio']} [{q:.2f}]")
                lines.append(f"  [{sub}] {grp:20s} (n={len(oo):3d}) " + "  ".join(txt))
    json.dump(res, open(os.path.join(OUT, "stack.json"), "w"), indent=1, default=float)
    open(os.path.join(OUT, "stack.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def ok_days():
    """Days (int, UTC) with detector output at >= MIN_STA core stations (run log)."""
    L = pd.read_csv(os.path.join(W, "det", "run_log.csv"), dtype=str)
    L = L[L.status == "ok"]
    n = L.groupby("tag").sta.nunique()
    return set(pd.to_datetime(n[n >= MIN_STA].index.str[:8]).tz_localize("UTC").astype("int64") // 10 ** 9 // 86400)


def storm():
    G = pd.read_parquet(os.path.join(W, "events.parquet"))
    G = G[G.snr >= 6]
    T = pd.read_csv(os.path.join(OUT, "targets.csv"))
    T["t0"] = pd.to_datetime(T.t0, utc=True, format="ISO8601")
    t0s = T.t0.astype("int64").to_numpy() / 1e9
    iso = np.array([not np.any((t0s > t - 7 * 86400) & (t0s < t - GAP * 86400)) for t in t0s])
    okd = ok_days()
    sets = {lab: np.sort(G[G.label == lab].t.to_numpy()) for lab in ["su", "other"]}
    su = G[G.label == "su"].sort_values("t")
    tsu, ns = su.t.to_numpy(), su.n_sta.to_numpy()
    W3 = {"1 h": 1 / 24, "6 h": 0.25, "24 h": 1.0}

    def parts(t0):
        d0 = int(t0 // 86400)
        if not all((d0 + k) in okd for k in range(int(BG[0]), 1)):
            return None
        o = {}
        for lab, tt in sets.items():
            bg = (np.searchsorted(tt, t0 + BG[1] * 86400) - np.searchsorted(tt, t0 + BG[0] * 86400)) / (BG[1] - BG[0])
            for w, d in W3.items():
                o[f"{lab} {w}"] = (np.searchsorted(tt, t0 - GAP * 86400) - np.searchsorted(tt, t0 - d * 86400), bg * d)
        o["weak_pre"] = ns[(tsu >= t0 - 0.25 * 86400) & (tsu < t0 - GAP * 86400)] == MIN_STA
        o["weak_bg"] = ns[(tsu >= t0 + BG[0] * 86400) & (tsu < t0 + BG[1] * 86400)] == MIN_STA
        return o

    null, tries = [], 0
    while len(null) < 3000 and tries < 150000:
        tries += 1
        x = t0s[RNG.integers(0, len(t0s))] - RNG.uniform(4, PRE - (BG[1] - BG[0]) - 16) * 86400
        if np.all(np.abs(t0s - x) > 3 * 86400):
            o = parts(x)
            if o:
                null.append(o)
    rat = lambda os_, k: (lambda v: v[0] / v[1] if v[1] else np.nan)(np.sum([o[k] for o in os_], axis=0))
    res, lines = {}, [f"isolated big events, events at >= {MIN_STA} crater stations with SNR >= 6; other = non-su; "
                      f"window before / days {BG[0]:.0f}..{BG[1]:.0f} [random 95%]; random times {len(null)}"]
    for k in ["largest PNSN su", "avalanche", "debris flow / lahar"]:
        obs = [o for o in (parts(t) for t in t0s[(T.kind == k).to_numpy() & iso]) if o]
        r = res[k] = dict(n=len(obs))
        ix = RNG.integers(0, len(null), (2000, len(obs)))
        lines.append(f"\n{k} (n={len(obs)})")
        for lab in ["su", "other", "su / other"]:
            txt = []
            for w in W3:
                if lab == "su / other":
                    v = rat(obs, f"su {w}") / rat(obs, f"other {w}")
                    a_ = np.array([o[f"su {w}"] for o in null])[ix].sum(1); b_ = np.array([o[f"other {w}"] for o in null])[ix].sum(1)
                    q = np.quantile((a_[:, 0] / np.maximum(a_[:, 1], 1e-9)) / (b_[:, 0] / np.maximum(b_[:, 1], 1e-9)), .95)
                else:
                    v = rat(obs, f"{lab} {w}")
                    a_ = np.array([o[f"{lab} {w}"] for o in null])[ix].sum(1)
                    q = np.quantile(a_[:, 0] / np.maximum(a_[:, 1], 1e-9), .95)
                r[f"{lab} {w}"] = dict(ratio=round(float(v), 2), random_95=round(float(q), 2))
                txt.append(f"{w} x{v:.2f} [{q:.2f}]")
            lines.append(f"  {lab:10s} " + "  ".join(txt))
        wp, wb = np.concatenate([o["weak_pre"] for o in obs]), np.concatenate([o["weak_bg"] for o in obs])
        r.update(weak_before=round(float(wp.mean()), 2), n_before=len(wp), weak_background=round(float(wb.mean()), 2))
        lines.append(f"  su seen by only {MIN_STA} stations: 6 h before {wp.mean():.0%} (n {len(wp)}), background {wb.mean():.0%}")
    json.dump(res, open(os.path.join(OUT, "storm.json"), "w"), indent=1)
    open(os.path.join(OUT, "storm.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["targets", "lists", "prefetch", "detect", "events", "stack", "storm"])
    a = ap.parse_args()
    os.makedirs(W, exist_ok=True)
    dict(targets=targets, lists=lists, prefetch=prefetch, detect=detect, events=events, stack=stack, storm=storm)[a.step]()
