"""One event per group (Wes Thelen, 23 Nov 2026): inside each associated group, find the transient most stations share,
keep only the stations whose onset fits it, and split off any second transient that enough stations share.

Why: detections are 100 s windows on a 10 s step, so a group's member stations can be 'in' the event for minutes and two
separate events (or an event plus noise bursts) end up in one group. A source within ~20 km of the summit reaches every
station within about TAU s (S at 3 km/s across the 40 km network ~13 s; most Rainier events much less).

Per group, on the stored 1 s envelopes (envelope_pass.py: log10 mean square, Z, 1-20 Hz):
  window   first detection start - PRE_S .. last detection start + POST_S
  noise    per station, median envelope over the NOISE_S before the window
  transient  run of >= MIN_RUN_S s above noise + ON_DB (in dB), dips of up to GAP_S s bridged (coda flicker stays one
           run); onset = its first second, size = its peak over noise; kept if size >= MIN_DB and >= station max - REL_DB
  station picks  every transient of every member station (up to MAX_PER_STA, largest first)
  sub-events  sort all onsets; repeatedly place a TAU s window where it holds the most stations (one onset per station,
            the largest; ties: larger summed size), keep it if >= MIN_STA stations, mark its onsets used (--mode best).
            --mode first: start each window at the earliest unused onset instead (v3 first build, TAU 12).
  dominant  the cluster with most stations (tie: larger summed size); its stations = core stations, its onset = event
            onset; member stations without a pick in it are outliers.
Out: <out>/split.csv  one row per (group, sub-event): event_id, k (0 = dominant), onset, n_core, stations, sizes,
     n_members, n_sub (sub-events with >= MIN_STA stations in the group).

  ~/miniconda3/envs/surface/bin/python src/stations/event_split.py --cat <catalog dir> --env <env dir> --out <dir> [--tau 12]
"""
import os, glob, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd

PRE_S, POST_S, NOISE_S = 30, 100, 120
ON_DB, MIN_RUN_S, GAP_S = 6.0, 2, 5         # run: >= MIN_RUN_S s above noise + ON_DB, dips up to GAP_S s bridged
MIN_DB, REL_DB = 10.0, 12.0                 # a pick must peak >= MIN_DB over noise and within REL_DB of the station's largest
TAU, MIN_STA, MAX_PER_STA = 15.0, 3, 4
MODE = "best"     # best (25 Nov 2026): put each TAU window where it catches the most stations; first: start at the earliest
                  # unused onset (the 12 s v3 rule, which cut events in two when one station was early; Wes week: pieces 14 -> 9)
_ENV = {}


def env(env_dir, sta, day):
    k = (sta, day)
    if k not in _ENV:
        p = os.path.join(env_dir, day[:4], f"{sta}_{day}.npz")
        if os.path.exists(p):
            z = np.load(p); _ENV[k] = (float(z["e0"]), z["lms"].astype(np.float32))
        else:
            _ENV[k] = None
    return _ENV[k]


def picks(env_dir, sta, a, b):
    """Transients of one station between POSIX a and b: list of (onset, size_db)."""
    x = []
    for day in sorted({pd.Timestamp(t, unit="s").strftime("%Y%m%d") for t in (a - NOISE_S, b)}):
        e = env(env_dir, sta, day)
        if e is not None:
            x.append(e)
    if not x:
        return []
    t = np.concatenate([e0 + np.arange(len(l)) for e0, l in x]); l = np.concatenate([l for _, l in x])
    nz = l[(t >= a - NOISE_S) & (t < a) & np.isfinite(l)]
    if len(nz) < NOISE_S / 2:
        return []
    noise = np.median(nz)
    w = (t >= a) & (t <= b)
    tt, db = t[w], 10 * (l[w] - noise)                       # dB over noise (lms is log10 power)
    on = np.isfinite(db) & (db > ON_DB)
    out, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while True:
                while j + 1 < len(on) and on[j + 1]:
                    j += 1
                nxt = np.flatnonzero(on[j + 1:j + 2 + GAP_S])
                if len(nxt) == 0:
                    break
                j = j + 1 + nxt[0]
            if j - i + 1 >= MIN_RUN_S:
                out.append((float(tt[i]), float(db[i:j + 1].max())))
            i = j + 1
        else:
            i += 1
    if not out:
        return []
    top = max(p[1] for p in out)
    return sorted((p for p in out if p[1] >= max(MIN_DB, top - REL_DB)), key=lambda p: -p[1])[:MAX_PER_STA]


def split_group(args):
    eid, stas, a, b, env_dir = args
    P = [(t, s, sta) for sta in stas for t, s in picks(env_dir, sta, a, b)]
    rows = []
    if P:
        P.sort()
        used = [False] * len(P)
        clusters = []
        if MODE == "best":                       # place each window where it catches the most stations, best first
            while True:
                top = None
                for i, (t0, _, _) in enumerate(P):
                    if used[i]:
                        continue
                    best = {}
                    for j in range(i, len(P)):
                        t, s, sta = P[j]
                        if t - t0 > TAU:
                            break
                        if not used[j] and (sta not in best or s > best[sta][1]):
                            best[sta] = (t, s, j)
                    key = (len(best), sum(v[1] for v in best.values()))
                    if top is None or key > top[0]:
                        top = (key, best)
                if top is None or len(top[1]) < MIN_STA:
                    break
                for t, s, j in top[1].values():
                    used[j] = True
                clusters.append(top[1])
        for i, (t0, _, _) in enumerate(P if MODE == "first" else []):
            if used[i]:
                continue
            best = {}
            for j in range(i, len(P)):
                t, s, sta = P[j]
                if t - t0 > TAU:
                    break
                if not used[j] and (sta not in best or s > best[sta][1]):
                    best[sta] = (t, s, j)
            for t, s, j in best.values():
                used[j] = True
            if len(best) >= MIN_STA:
                clusters.append(best)
        clusters.sort(key=lambda c: (-len(c), -sum(v[1] for v in c.values())))
        for k, c in enumerate(clusters):
            rows.append(dict(event_id=eid, k=k, onset=min(v[0] for v in c.values()), n_core=len(c),
                             stations=",".join(sorted(c)), sizes=",".join(f"{c[s][1]:.0f}" for s in sorted(c)),
                             n_members=len(stas), n_sub=len(clusters)))
    if not rows:
        rows.append(dict(event_id=eid, k=0, onset=np.nan, n_core=0, stations="", sizes="", n_members=len(stas), n_sub=0))
    return rows


def main():
    global TAU, MODE
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", required=True); ap.add_argument("--env", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--mode", choices=["first", "best"], default=MODE)
    ap.add_argument("--tau", type=float, default=TAU, help="cluster width in s (default %(default)s)")
    a = ap.parse_args()
    MODE = a.mode
    TAU = a.tau                                  # workers are forked after this, so they see it
    E = pd.read_csv(os.path.join(a.cat, "events.csv"))
    t1 = pd.to_datetime(E.t_first, utc=True, format="ISO8601").astype("int64") / 1e9
    t2 = pd.to_datetime(E.t_last, utc=True, format="ISO8601").astype("int64") / 1e9
    jobs = [(r.event_id, r.stations.split(","), x - PRE_S, y + POST_S, a.env) for r, x, y in zip(E.itertuples(), t1, t2)]
    with Pool(a.workers) as p:
        rows = [r for g in p.imap(split_group, jobs, chunksize=50) for r in g]
    S = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True); S.to_csv(os.path.join(a.out, "split.csv"), index=False)
    d = S[S.k == 0]
    print(f"{len(E)} groups; dominant sub-event n_core: {d.n_core.describe().round(1).to_dict()}; groups with >= 2 sub-events: {(d.n_sub >= 2).sum()}")


if __name__ == "__main__":
    main()
