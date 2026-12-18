"""Location inputs for catalog events, one day at a time (stage 1 of the catalog locations; locate.py is stage 2).
Every station-day within 22 km of the summit is read once (relabel_stream.read_station / window, the same reads as
the relabel run) and each event is cut from it. Event onset `start` = relabel tref (catalog_v2 t - 25 s).

Per event and station:
  a4       candidate first-arrival picks of the surface-event picker (a4.py: 3 seeds, earthquake-P veto, surfcat
           threshold) on ZNE counts at 100 Hz from start-125 to start+235 s, searched in start-60 .. +150 s, exactly
           as surfcat's ESEC test picks (esec_locate.pick, with tref = start: esec_check.py 'catalog')
  env      the env-loc envelope (envmethods: vertical, 1-8 Hz, robust SNR >= 5, 5 Hz, 0.2 Hz lowpass) from
           start-20 to +200 s, its onset / peak / centroid time and SNR
  amp      AmpLoc's corrected station amplitudes and SNRs at 3 and 6 Hz in eight 15 s windows from start-5 s,
           noise = the 120 s before (amploc_fast.py, which reproduces AmpLoc exactly; surfcat's ESEC windows).
           AmpLoc's own station list: the 30 stations plus CARB, CRYS, KAVK, LONE, LONR, PR02, SR41, STYX.
Out per day: days/<date>/cand.csv (id, net, sta, t, p, best), env_times.csv, env.npz (envelopes for XCOR),
amps.csv (id, win, freq, nslc, amp, snr), DONE.

  PYTHONPATH=/data/wsd01/ak287/relabel/pylib:/home/ak287/surfcat/src ~/miniconda3/envs/seisbench-310/bin/python \
      src/locate/extract.py --out /data/wsd01/ak287/locate --start 2016-06-01 --end 2016-06-02 [--ids ids.csv]
LOC_STATIONS=net.sta,... (env; also read by xcor.py and locate.py): only these stations, e.g. the 16 of catalog v3.
--ids: a CSV with column id (relabel ids, e.g. "v2_123") to keep, e.g. the su and px of labels.csv; default: all.
"""
import os, sys, time, json, argparse
os.environ.setdefault("OMP_NUM_THREADS", "2")
from multiprocessing import Pool
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "..", "retrain"))
import relabel_stream as R                                  # noqa: E402
from pick_summit import STATIONS                            # noqa: E402

SR = 100
A4_PRE, A4_POST = 125, 235                                  # a4 input window around start, s
READ_PRE, READ_POST = 160, 240                              # cut around start, s: a4 window and AmpLoc's noise block
AMP_WINS = [-5 + 15 * k for k in range(8)]                  # AmpLoc window starts, s from start
# Window-timing fix (2 Dec 2026, uw62169196: the catalog onset can come after the real onset, so window 0 opened after the
# loudest station's peak and the envelope window could not see the onset). Off by default (= the runs so far):
#   AMP_GRID=dense   AmpLoc amplitudes on a 5-s grid of 15-s windows from -40 to +115 s (amps.csv gets 'off', s from
#                    start); locate.py then takes 8 windows from the measured envelope onset - 5 s
#   ENV_PRE=40       envelope window from start - ENV_PRE (default 20; envmethods.PRE), so onsets up to ENV_PRE - 10 s
#                    before start are visible; with ENV_ONSET=run (envmethods.ONSET_MODE) so an earlier transient in the
#                    longer window does not become the onset
#   A4_FROM=<dir>    reuse that run's cand.csv (a4 picks; their search window is already -60 .. +150 s) instead of the GPU
DENSE = os.environ.get("AMP_GRID") == "dense"
if DENSE:
    AMP_WINS = list(range(-40, 116, 5))
    READ_PRE = 195                                          # AmpLoc noise block (120 s) + filter buffer before -40 s
ENV_PRE = float(os.environ.get("ENV_PRE", 20))
A4_FROM = os.environ.get("A4_FROM")
import envmethods as _E                                     # module level, so the forked workers see it too
_E.PRE = ENV_PRE
_E.ONSET_MODE = os.environ.get("ENV_ONSET", "first")
AMP_EXTRA = ["CC.CARB", "CC.CRYS", "CC.KAVK", "CC.LONE", "CC.LONR", "CC.PR02", "CC.SR41", "CC.STYX"]
_AMP = None
LOC_STATIONS = set(filter(None, os.environ.get("LOC_STATIONS", "").split(",")))   # net.sta to cut; empty: all
SEARCH = (-60, 150)                                         # pick search, s from start
PREF = ["HH", "BH", "EH"]                                   # surfcat's band order (esec_locate.to_arrays)


def a4_array(st, t0):
    """(3, n) float32 ZNE counts at 100 Hz from t0, as esec_locate.to_arrays for one station; None without Z."""
    n = (A4_PRE + A4_POST) * SR
    band = next((b for b in PREF if st.select(channel=b + "?")), None)
    if band is None:
        return None
    s = st.select(channel=band + "?").copy()
    s.merge(method=1, fill_value=0)
    x = np.zeros((3, n), np.float32)
    for tr in s:
        c = {"Z": 0, "N": 1, "1": 1, "E": 2, "2": 2}.get(tr.stats.channel[-1])
        if c is None:
            continue
        tr = tr.copy(); tr.detrend("demean")
        if tr.stats.sampling_rate != SR:
            tr.resample(SR)
        i0 = int(round((tr.stats.starttime - t0) * SR))
        d = tr.data.astype(np.float32)
        a, b = max(i0, 0), min(i0 + len(d), n)
        if b > a:
            x[c, a:b] = d[a - i0:b - i0]
    return x if np.any(x[0]) else None


def env_one(st, start, coords):
    """This station's env-loc envelope: (offset of its first sample from start (s), float32 data at 5 Hz, snr) or
    None. envmethods.envelopes on a one-station stream; the 3-trace minimum is applied per event later."""
    import envmethods as E
    f, _ = E.envelopes(st, start, coords)
    if not len(f):
        return None
    tr = f[0]
    e = tr.copy()
    if e.stats.npts % 2 == 1:
        e.trim(e.stats.starttime, e.stats.endtime + 1.0 / e.stats.sampling_rate, pad=True, fill_value=0)
    from obspy.signal.filter import envelope
    e.data = envelope(e.data); e.resample(E.FS_ENV); e.filter("lowpass", freq=E.LOWPASS)
    e.trim(tr.stats.starttime + E.DT, tr.stats.endtime - E.DT)
    return float(e.stats.starttime - start), e.data.astype(np.float32), E.snr(tr)


def amps(st, t):
    """AmpLoc amplitudes of one station for one event: DataFrame (win, freq, nslc, amp, snr) or None."""
    global _AMP
    import amploc_fast as A
    if _AMP is None:
        _AMP = A.AmpLocSetup()
    d = A.amploc_amplitudes(st, [t + w for w in AMP_WINS], _AMP)
    if not len(d):
        return None
    if DENSE:
        d["off"] = [AMP_WINS[w] for w in d.win]
        return d[["win", "off", "freq", "nslc", "amp", "snr"]]
    return d[["win", "freq", "nslc", "amp", "snr"]]


def cut_station(args):
    """All events of the day at one station: [(event index, a4 array, envelope, amplitudes); each may be None]."""
    ns, day, starts = args
    net, sta = ns.split(".")
    near = ns in STATIONS
    coords = {(net, sta): STATIONS[ns]} if near else {}
    t0 = time.time()
    raw = R.read_station(ns, day)
    out, err = [], 0
    if any(raw.values()):
        for i, s in enumerate(starts):
            t = R.utc(s)
            x = e = a = None
            try:
                st = R.window(raw, t - READ_PRE, t + READ_POST)
                if near:
                    x = a4_array(st, t - A4_PRE)
                    e = env_one(st.slice(t - ENV_PRE - 1, t + 201), t, coords) if x is not None else None   # gaps outside env-loc's window don't count
                    if A4_FROM:
                        x = None                                   # picks come from A4_FROM; only the envelope is needed
                a = amps(st, t)
            except Exception:
                err += 1
            if x is not None or e is not None or a is not None:
                out.append((i, x, e, a))
    return ns, out, time.time() - t0, err


def run_day(day, ev, cut, out, a4):
    d = os.path.join(out, "days", day)
    os.makedirs(d, exist_ok=True)
    tm = dict(n_events=len(ev), cut_errors=int(sum(c[3] for c in cut)), read_cut_s=round(sum(c[2] for c in cut), 1))
    keys, X, env, amp = [], [], {}, []
    for ns, rows, *_ in cut:
        for i, x, e, a in rows:
            if x is not None:
                keys.append((i, ns)); X.append(x)
            if e is not None:
                env[(i, ns)] = e
            if a is not None:
                amp.append(a.assign(id=ev.id.iloc[i]))
    (pd.concat(amp) if amp else pd.DataFrame(columns=["win", "freq", "nslc", "amp", "snr", "id"])).to_csv(
        os.path.join(d, "amps.csv"), index=False)
    t = time.time()
    lo, hi = (A4_PRE + SEARCH[0]) * SR, (A4_PRE + SEARCH[1]) * SR
    rows = []
    if A4_FROM:
        X = []
        src = os.path.join(A4_FROM, "days", day, "cand.csv")
        old = pd.read_csv(src) if os.path.exists(src) and os.path.getsize(src) > 1 else pd.DataFrame(columns=["id", "net", "sta", "t", "p", "best"])
        rows = old[old.id.isin(set(ev.id))].to_dict("records")
    for c0 in range(0, len(X), 512) if X else []:                         # bounded host memory for the probabilities
        P = a4.probs(np.stack(X[c0:c0 + 512]))
        for (i, ns), pe in zip(keys[c0:c0 + 512], P):
            at, pv = a4.candidates(pe, lo, hi)
            if len(at):
                jb = at[np.argmax(pv)]
                net, sta = ns.split(".")
                rows += [dict(id=ev.id.iloc[i], net=net, sta=sta, t=round(j / SR - A4_PRE, 2), p=round(float(v), 3),
                              best=bool(j == jb)) for j, v in zip(at, pv)]
    tm["a4_s"] = round(time.time() - t, 1)
    pd.DataFrame(rows, columns=["id", "net", "sta", "t", "p", "best"]).to_csv(os.path.join(d, "cand.csv"), index=False)

    import envmethods as E
    from obspy import Trace, Stream, UTCDateTime
    trows, npz = [], {}
    by_ev = {}
    for (i, ns), e in env.items():
        if e[2] is not None and np.isfinite(e[2]) and e[2] >= E.SNR_MIN:
            by_ev.setdefault(i, []).append((ns, e))
    for i, lst in by_ev.items():
        if len(lst) < 3:                                       # env-loc needs 3 envelopes
            continue
        st = Stream()
        for ns, (off, data, snr) in sorted(lst):
            net, sta = ns.split(".")
            st += Trace(data.astype(np.float64), header=dict(network=net, station=sta, sampling_rate=E.FS_ENV,
                                                             starttime=UTCDateTime(0) + off))
        trows += [dict(r, id=ev.id.iloc[i]) for r in E.env_times(st, UTCDateTime(0))]
        for ns, (off, data, snr) in lst:
            npz[f"{ev.id.iloc[i]}|{ns}|{off:.3f}|{snr:.2f}"] = data
    pd.DataFrame(trows).to_csv(os.path.join(d, "env_times.csv"), index=False)
    np.savez_compressed(os.path.join(d, "env.npz"), **npz)
    tm["n_event_stations"] = len(X); tm["n_env_events"] = len({k.split("|")[0] for k in npz})
    json.dump(tm, open(os.path.join(d, "timing.json"), "w"))
    open(os.path.join(d, "DONE"), "w").write(f"{len(ev)} events\n")
    print(day, json.dumps(tm), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/data/wsd01/ak287/locate")
    ap.add_argument("--start"); ap.add_argument("--end")
    ap.add_argument("--procs", type=int, default=24)
    ap.add_argument("--ahead", type=int, default=2)
    ap.add_argument("--ids")
    a = ap.parse_args()
    from multiprocessing import Semaphore
    from a4 import A4
    pool = Pool(a.procs, R.init_worker, (Semaphore(6),))      # before CUDA starts
    a4 = None if A4_FROM else A4()
    cat = R.catalog_days()
    keep = set(pd.read_csv(a.ids).id) if a.ids else None
    days = [d for d in pd.date_range(a.start, a.end, inclusive="left").strftime("%Y-%m-%d")
            if not os.path.exists(os.path.join(a.out, "days", d, "DONE"))]
    jobs = {}

    def evs(day):
        ev = cat.get(day)
        if ev is None:
            return None
        return ev[ev.id.isin(keep)].reset_index(drop=True) if keep is not None else ev

    def submit(k):
        if k < len(days):
            ev = evs(days[k])
            jobs[k] = (ev, pool.map_async(cut_station, [(ns, days[k], ev.tref.tolist()) for ns in list(STATIONS) + AMP_EXTRA
                                                                       if not LOC_STATIONS or ns in LOC_STATIONS],
                                          chunksize=1)
                       if ev is not None and len(ev) else None)
    for k in range(a.ahead):
        submit(k)
    for k, day in enumerate(days):
        ev, job = jobs.pop(k)
        cut = job.get() if job else []
        submit(k + a.ahead)
        if not cut:
            os.makedirs(os.path.join(a.out, "days", day), exist_ok=True)
            open(os.path.join(a.out, "days", day, "DONE"), "w").write("0 events\n")
            continue
        run_day(day, ev, cut, a.out, a4)


if __name__ == "__main__":
    main()
