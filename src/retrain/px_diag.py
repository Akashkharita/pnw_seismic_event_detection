"""Why does the model call summit su px? Physical features (su_features.py, Z only) on four populations:
training px and su (velocity events.h5), and the summit gate detections (gate_v6) the model called px or su.

Every window is onset-20 s .. onset+80 s at 50 Hz, velocity, onset from su_features.detect_onset (training: the
catalog pick at 110 s). The summit detections carry the local hour, so night px (no quarry blasts) can be told
from day px.

Run with the surface env:  python src/retrain/px_diag.py --out /data/wsd01/ak287/px_diag
"""
import os, sys, glob, argparse
from multiprocessing import Pool
import numpy as np, pandas as pd, h5py
import obspy
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
from su_features import extract_features, detect_onset, FEATURE_NAMES
from response import to_velocity

DATA = "/data/wsd01/ak287/quakexnet_retrain_vel"
GATE = "/data/wsd01/ak287/gate_v6"
FS, ONSET, PRE, POST = 50, 5500, 20, 80


def feats(x, fs=FS):
    tr = obspy.Trace(np.asarray(x, np.float64), header=dict(sampling_rate=fs))
    return extract_features(tr, pre_seconds=PRE)


def snr_db(x, fs=FS):
    """Peak over noise of the 1-20 Hz sliding RMS (detect_onset), around the cut's onset at PRE s."""
    tr = obspy.Trace(np.asarray(x, np.float64), header=dict(sampling_rate=fs))
    return detect_onset(tr, tr.stats.starttime + PRE + 30, search_before=PRE + 30, search_after=POST - 30)[1]


def train_chunk(rows):
    with h5py.File(os.path.join(DATA, "events.h5")) as f:
        Z = f["X"][rows[0]:rows[-1] + 1, 2, ONSET - PRE * FS:ONSET + POST * FS]
    out = []
    for i, z in zip(rows, Z):
        d = feats(z); d["row"] = i; d["snr_db"] = snr_db(z); out.append(d)
    return out


def summit_day(path):
    from daily_detection_gpu import clean_stream
    from pnwstore import WaveformClient
    d = pd.read_csv(path)
    d = d[d["class"].isin(["px", "su"])]
    if not len(d):
        return []
    net, sta = d.network.iloc[0], d.station.iloc[0]
    day = UTCDateTime(UTCDateTime(d.start_time.min()).date)          # pnwstore serves one day per request
    t0 = max(UTCDateTime(d.start_time.min()) - 300, day)
    t1 = min(UTCDateTime(d.start_time.max()) + 600, day + 86400 - 0.01)
    try:
        st = WaveformClient().get_waveforms(network=net, station=sta, channel="*Z", location="*", starttime=t0, endtime=t1)
        st = clean_stream(st)
        to_velocity(st)
        tr = [t for t in st if t.stats.channel.endswith("Z")][0]
        tr.resample(FS)
    except Exception as e:
        print(path, repr(e), flush=True)
        return []
    out = []
    for r in d.itertuples():
        pk = UTCDateTime(r.peak_time)
        on, s = detect_onset(tr, pk + 30, search_before=40, search_after=70)
        if on is None:
            continue
        c = tr.slice(on - PRE, on + POST)
        if c.stats.npts < (PRE + POST) * FS * 0.95:
            continue
        f = extract_features(c, pre_seconds=PRE)
        h = (UTCDateTime(on).hour - 8) % 24                     # PST, no DST (good enough for a day/night split)
        f.update(station=sta, cls=r._3, onset=str(on), local_hour=h, snr_db=s, det_snr=r.snr, max_prob=r.max_prob)
        out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--procs", type=int, default=32)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ev = pd.read_csv(os.path.join(DATA, "events.csv"))
    tp = os.path.join(a.out, "train_feats.csv")
    if not os.path.exists(tp):
        rows = np.where(ev.cls.isin(["px", "su"]).to_numpy())[0]
        chunks = [rows[j:j + 200] for j in range(0, len(rows), 200)]
        # contiguous chunks keep h5 reads cheap; rows of other classes inside a chunk are read but dropped
        chunks = [np.arange(c[0], c[-1] + 1) for c in chunks]
        with Pool(a.procs) as p:
            res = [x for r in p.imap_unordered(train_chunk, chunks) for x in r]
        t = pd.DataFrame(res).drop_duplicates("row").set_index("row").join(ev)
        t = t[t.cls.isin(["px", "su"])]
        t["local_hour"] = (t.source_origin_time.str[11:13].astype(float) - 8) % 24
        t.to_csv(tp)
        print("train", t.cls.value_counts().to_dict(), flush=True)

    sp = os.path.join(a.out, "summit_feats.csv")
    if not os.path.exists(sp):
        files = sorted(glob.glob(os.path.join(GATE, "*", "*_events.csv")))
        with Pool(min(a.procs, 16)) as p:
            res = [x for r in p.imap_unordered(summit_day, files) for x in r]
        s = pd.DataFrame(res)
        s.to_csv(sp, index=False)
        print("summit", s.cls.value_counts().to_dict(), flush=True)


if __name__ == "__main__":
    main()
