"""Three-component waveforms at the nearest 3-component stations, for proper P/S picking (7 Dec 2026).

wave_multi holds vertical channels only, so PhaseNet ran with zeroed horizontals (impulse_features.py). Here, per event
(env_store events: references and the 765 ref-matched su), the stations within KM of the event are tried nearest first
(feasibility.stations, other_volcanoes.raw_station: pnwstore to 2022, EarthScope after); a station is kept when it has
a vertical and two horizontal channels (E/N or 1/2) of one instrument covering >= 80% of the window; up to N_KEEP.
Window: t0 - PRE ... t0 + POST.
  ~/miniconda3/envs/surface/bin/python src/source/fetch3c.py [--groups refs|su|all] [--ids FILE] [--events CSV]
Out: W/full_net/wave3c/<id>.npz (per station: data (3, n) as Z, H1, H2; fs; distance; channel codes), fetch3c.log
"""
import os, sys, argparse, warnings
from multiprocessing import Pool, Semaphore
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "subtype")); sys.path.insert(0, os.path.join(HERE, "..", "retrain")); sys.path.insert(0, os.path.join(HERE, ".."))
import feasibility as FZ                                       # noqa: E402
W = "/data/wsd01/ak287/source/epoch"; O = f"{W}/full_net/wave3c"
KM, N_TRY, N_KEEP, PRE, POST = 15.0, 8, 3, 60, 240


def fetch_one(r, S):
    p = os.path.join(O, f"{r['id']}.npz")
    if os.path.exists(p):
        return "skip"
    warnings.filterwarnings("ignore")
    from obspy import UTCDateTime
    from other_volcanoes import raw_station
    t0 = pd.Timestamp(r["t0"]); s = S[(S.start <= t0) & (S.end > t0)].copy()
    s["d"] = FZ.km(s.lat, s.lon, r["lat"], r["lon"]); s = s[s.d <= KM].sort_values("d").drop_duplicates("ns").head(N_TRY)
    a = UTCDateTime(t0.to_pydatetime()) - PRE; b = UTCDateTime(t0.to_pydatetime()) + POST; keep = {}
    for ns, d in zip(s.ns, s.d):
        if len(keep) >= N_KEEP:
            break
        try:
            st = raw_station(ns, a, b)
        except Exception:
            continue
        if not len(st):
            continue
        st.merge(fill_value=0)
        for band in sorted({tr.stats.channel[:2] for tr in st}, key=lambda x: {"HH": 0, "BH": 1, "EH": 2}.get(x, 3)):
            z = st.select(channel=band + "Z"); h = [tr for tr in st if tr.stats.channel[:2] == band and tr.stats.channel[2] in "EN12"]
            if len(z) and len(h) >= 2:
                trs = [max(z, key=lambda x: x.stats.npts)] + sorted(h, key=lambda x: x.stats.channel)[:2]
                fs = trs[0].stats.sampling_rate; n = min(t.stats.npts for t in trs)
                if n < 0.8 * (b - a) * fs or any(t.stats.sampling_rate != fs for t in trs):
                    continue
                keep[ns] = dict(data=np.stack([t.data[:n].astype(np.float32) for t in trs]), fs=fs, d_km=float(d),
                                cha=[t.stats.channel for t in trs], start=str(trs[0].stats.starttime))
                break
    np.savez_compressed(p + ".tmp.npz", sites=np.array([keep], dtype=object), t0=str(r["t0"]), allow_pickle=True)
    os.replace(p + ".tmp.npz", p)
    return len(keep)


def _fetch(args):
    try:
        return fetch_one(*args)
    except Exception as ex:
        return "error " + repr(ex)[:120]


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--groups", default="refs"); ap.add_argument("--ids", default=None,
        help="file with one su id per line, taken from env_store_sample/events.csv (t0, lat, lon)")
    ap.add_argument("--events", default=None, help="csv with id, t0, lat, lon (e.g. other volcanoes)"); a = ap.parse_args()
    os.makedirs(O, exist_ok=True)
    if a.events:
        E = pd.read_csv(a.events)
    elif a.ids:
        ids = set(open(a.ids).read().split()); E = pd.read_csv(f"{W}/env_store_sample/events.csv"); E = E[E.id.isin(ids)]
    else:
        E = pd.read_csv(f"{W}/env_store/events.csv"); E = E[E.group != "noise"]
        E = E[E.group != "su"] if a.groups == "refs" else (E[E.group == "su"] if a.groups == "su" else E)
    S = FZ.stations(); todo = [r for r in E.to_dict("records") if not os.path.exists(os.path.join(O, f"{r['id']}.npz"))]
    print(len(E), "events,", len(todo), "to fetch", flush=True); err = 0
    with Pool(8, FZ.init_worker, (Semaphore(4),)) as pool:
        for i, s in enumerate(pool.imap_unordered(_fetch, [(r, S) for r in todo], chunksize=1)):
            err += str(s).startswith("error")
            if str(s).startswith("error") or i % 50 == 0:
                print(f"fetched {i + 1}/{len(todo)} errors {err}: {s}", flush=True)
    print("FETCH3C_DONE", err, "errors", flush=True)


if __name__ == "__main__":
    main()
