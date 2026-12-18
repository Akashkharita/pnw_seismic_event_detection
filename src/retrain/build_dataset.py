"""Build the QuakeXNet retraining set: long traces with known onsets, so training windows can put the onset anywhere.

eq / px from PNWML comcat and su from PNWML exotic (analyst picks), all <= 2022, re-fetched from pnwstore as
onset -110 s .. +170 s (280 s). Preprocessing matches the detector up to the window step: clean_stream, then a
zero-phase 25 Hz lowpass and 100 -> 50 Hz decimation. Noise traces come straight from PNWML noise (150 s).

Out (in --out):
  events.h5   X (N, 3, 14000) float16, ENZ, each trace scaled by its max |x|; env (N, 280) float32,
              Z 1-20 Hz 1 s mean-square envelope of the same scaled trace; onset at sample 5500 (110 s)
  events.csv  one row per X row
  noise.h5    X (M, 3, 7500) float16;  noise.csv

--velocity: remove the instrument response (response.to_velocity) right after clean_stream, for events and for
the PNWML noise traces, so traces are ground velocity, not counts (v6 onward; v4/v5 data are counts).

Run with the surface env:  python src/retrain/build_dataset.py --out /data/wsd01/ak287/quakexnet_retrain
"""
import os, sys, time, argparse
from types import SimpleNamespace
from multiprocessing import Pool
import numpy as np, pandas as pd, h5py, obspy
from obspy import UTCDateTime
from scipy.signal import butter, sosfiltfilt

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from daily_detection_gpu import clean_stream
from response import to_velocity, get_inventory

PNWML = "/data/whd02/niyiyu_data/PNWML/"
PRE, POST, FS = 110, 170, 50
NS = (PRE + POST) * FS
SOS_ENV = butter(4, [1, 20], "bandpass", fs=FS, output="sos")
COMP = {"E": 0, "2": 0, "N": 1, "1": 1, "Z": 2}

_PNW = None
VELOCITY = False


def _init(velocity=False):
    global _PNW, VELOCITY
    VELOCITY = velocity
    from pnwstore import WaveformClient
    _PNW = WaveformClient()


def snr_last(v):
    return v.astype(str).str.split("|").str[-1].astype(float)


def select(n_eq, seed):
    c = pd.read_csv(PNWML + "comcat/metadata.csv", low_memory=False)
    e = pd.read_csv(PNWML + "exotic/metadata.csv", low_memory=False)
    out = []
    for df, cls, thr in [(c[c.source_type == "explosion"], "px", 1), (c[c.source_type == "earthquake"], "eq", 1),
                         (e[e.source_type == "surface event"], "su", -1)]:
        df = df[df.trace_P_arrival_sample.notna()].copy()
        df = df[snr_last(df.trace_snr_db) > thr]
        df["onset"] = [UTCDateTime(t) + p / f for t, p, f in
                       zip(df.trace_start_time, df.trace_P_arrival_sample, df.trace_sampling_rate_hz)]
        df = df[[o.year <= 2022 for o in df.onset]]
        if cls == "eq" and len(df) > n_eq:
            df = df.sample(n_eq, random_state=seed)
        df["cls"] = cls
        out.append(df)
    ev = pd.concat(out, ignore_index=True)
    keep = ["event_id", "cls", "station_network_code", "station_code", "station_channel_code", "onset",
            "source_latitude_deg", "source_longitude_deg", "source_origin_time"]
    ev = ev[[k for k in keep if k in ev]].copy()
    ev["onset"] = ev.onset.astype(str)
    return ev


def decimate(tr):
    if tr.stats.sampling_rate != 100:
        tr.resample(100.0)
    tr.filter("lowpass", freq=25, corners=4, zerophase=True)
    tr.data = tr.data[::2]
    tr.stats.sampling_rate = FS
    return tr


def work(row):
    i, net, sta, cha, onset = row
    t0 = UTCDateTime(onset) - PRE
    try:
        st = _PNW.get_waveforms(network=net, station=sta, channel=cha + "?", location="*",
                                starttime=t0 - 20, endtime=t0 + PRE + POST + 20)
    except Exception:
        return i, None, "fetch_error"
    if not len(st):
        return i, None, "empty"
    try:
        st = clean_stream(st)
        if VELOCITY:
            to_velocity(st)
            if not len(st):
                return i, None, "no_response"
        x = np.zeros((3, NS), dtype=np.float32)
        got = 0
        for tr in st:
            k = COMP.get(tr.stats.channel[-1])
            if k is None:
                continue
            tr = decimate(tr.copy())
            tr.detrend("demean")
            tr.trim(t0, t0 + NS / FS, pad=True, fill_value=0)
            d = tr.data[:NS]
            x[k, :len(d)] = d
            got += 1
        if got == 0 or (x[2] == 0).mean() > 0.05:
            return i, None, "gappy"
        x /= np.abs(x).max() + 1e-20
        z = sosfiltfilt(SOS_ENV, x[2].astype(np.float64)) ** 2
        env = z.reshape(-1, FS).mean(1).astype(np.float32)
        return i, (x.astype(np.float16), env), "ok"
    except Exception as e:
        return i, None, "error:" + repr(e)[:80]


def noise_velocity(d, r):
    """PNWML noise trace (3, n) counts, ENZ at 100 Hz -> velocity, or None if Z has no response."""
    inv = get_inventory(r.station_network_code, r.station_code)
    if inv is None:
        return None
    loc = "" if str(r.station_location_code) in ("--", "nan") else str(r.station_location_code)
    out = np.zeros_like(d)
    for k, comps in [(2, "Z"), (0, "E2"), (1, "N1")]:
        if not np.any(d[k]):
            continue
        if k < 2 and np.array_equal(d[k], d[2]):              # single-component station: PNWML repeats Z
            out[k] = out[2]
            continue
        for c in comps:
            tr = obspy.Trace(d[k].copy(), header=dict(network=r.station_network_code, station=r.station_code,
                             location=loc, channel=r.station_channel_code + c, sampling_rate=100,
                             starttime=UTCDateTime(r.trace_start_time)))
            st = to_velocity(obspy.Stream([tr]), inv)
            if len(st):
                out[k] = st[0].data
                break
        else:
            if k == 2:
                return None
            # horizontal without a response epoch in the StationXML: left zero, as a Z-only station
    return out


_NH = None
SOS_NOISE = butter(4, 25, "lowpass", fs=100, output="sos")


def noise_work(item):
    """One PNWML noise row -> (j, (3, 7500) float16 or None)."""
    global _NH
    j, r = item
    if _NH is None:
        _NH = h5py.File(PNWML + "noise/waveforms.hdf5", "r")
    b, s = r.trace_name.split("$")
    d = _NH["data"][b][int(s.split(",")[0])].astype(np.float64)   # PNWML stores ENZ
    if r.trace_sampling_rate_hz != 100 or d.shape[-1] < 15000 or (d[2] == 0).mean() > 0.05:
        return j, None
    if VELOCITY:
        d = noise_velocity(d, r)
        if d is None:
            return j, None
    d = sosfiltfilt(SOS_NOISE, d - d.mean(-1, keepdims=True), axis=-1)[:, :15000:2]
    return j, (d / (np.abs(d).max() + 1e-20)).astype(np.float16)


def build_noise(out, n, seed, velocity=False, procs=32):
    m = pd.read_csv(PNWML + "noise/metadata.csv", low_memory=False)
    m = m[pd.to_datetime(m.trace_start_time, utc=True, format="mixed").dt.year <= 2022]
    m = m.sample(min(n, len(m)), random_state=seed).reset_index(drop=True)
    X = np.zeros((len(m), 3, 7500), dtype=np.float16)
    ok = np.zeros(len(m), bool)
    with Pool(procs, initializer=_init, initargs=(velocity,)) as p:
        for j, x in p.imap_unordered(noise_work, ((j, SimpleNamespace(**r)) for j, r in enumerate(m.to_dict("records"))), chunksize=16):
            if x is not None:
                X[j], ok[j] = x, True
    with h5py.File(os.path.join(out, "noise.h5"), "w") as f:
        f["X"] = X[ok]
    m[ok].to_csv(os.path.join(out, "noise.csv"), index=False)
    print("noise", ok.sum(), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_eq", type=int, default=25000)
    ap.add_argument("--n_noise", type=int, default=25000)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--velocity", action="store_true", help="remove instrument response (ground velocity)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    if not os.path.exists(os.path.join(a.out, "noise.h5")):
        build_noise(a.out, a.n_noise, a.seed, a.velocity, a.procs)

    ev = select(a.n_eq, a.seed)
    print(ev.cls.value_counts().to_dict(), flush=True)
    rows = [(i, r.station_network_code, r.station_code, r.station_channel_code, r.onset) for i, r in ev.iterrows()]
    X = np.zeros((len(ev), 3, NS), dtype=np.float16)
    E = np.zeros((len(ev), NS // FS), dtype=np.float32)
    status = [""] * len(ev)
    # shards of SHARD rows go to parts/ as they finish, so a killed run resumes where it stopped
    parts = os.path.join(a.out, "parts")
    os.makedirs(parts, exist_ok=True)
    SHARD = 2000
    with Pool(a.procs, initializer=_init, initargs=(a.velocity,)) as p:
        for s0 in range(0, len(rows), SHARD):
            fn = os.path.join(parts, f"part_{s0:06d}.npz")
            if not os.path.exists(fn):
                chunk = rows[s0:s0 + SHARD]
                Xs = np.zeros((len(chunk), 3, NS), dtype=np.float16)
                Es = np.zeros((len(chunk), NS // FS), dtype=np.float32)
                ss_ = [""] * len(chunk)
                for i, res, s in p.imap_unordered(work, chunk, chunksize=4):
                    ss_[i - s0] = s
                    if res is not None:
                        Xs[i - s0], Es[i - s0] = res
                np.savez(fn + ".tmp.npz", X=Xs, E=Es, status=np.array(ss_))
                os.replace(fn + ".tmp.npz", fn)
            d = np.load(fn)
            X[s0:s0 + SHARD], E[s0:s0 + SHARD] = d["X"], d["E"]
            status[s0:s0 + SHARD] = list(d["status"])
            print(s0 + SHARD, len(rows), time.strftime("%H:%M:%S"), flush=True)
    ev["status"] = status
    print(ev.groupby("cls").status.value_counts().to_string(), flush=True)
    ok = (ev.status == "ok").to_numpy()
    with h5py.File(os.path.join(a.out, "events.h5"), "w") as f:
        f["X"] = X[ok]
        f["env"] = E[ok]
    ev[ok].to_csv(os.path.join(a.out, "events.csv"), index=False)
    ev[~ok].to_csv(os.path.join(a.out, "events_failed.csv"), index=False)


if __name__ == "__main__":
    main()
