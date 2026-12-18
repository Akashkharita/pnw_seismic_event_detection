"""Onset-position shift test for the deployed QuakeXNet (v3).

For PNWML training traces (px, eq with analyst P picks; su with the 70 s placeholder),
slide a 100 s window in 1 s steps so the onset sits from 100 s into the window down to
-60 s (coda only), and record the softmax at each position. Training only ever used
onset positions of 5-40 s.

Run with the amploc env:  python src/review/shift_test/shift_test.py --n 200
"""
import os, sys, time, argparse
import numpy as np, pandas as pd, torch, obspy
from obspy import UTCDateTime

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))
from daily_detection_gpu import GPUDetector, clean_stream, IN_SAMPLES, FS

# the copy in ~/PNW_Seismic_Event_Classification/data/pnw_ml/ has su trace_start_time 50 s late; use the originals
META = "/data/whd02/niyiyu_data/PNWML/"
OFFSETS = np.arange(100, -61, -1)          # onset position inside the window (s)
PRE, POST = 110, 170                       # fetch window around the onset (s)

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200)
ap.add_argument("--out", default=os.path.join(HERE, "shift_probs.npz"))
args = ap.parse_args()

try:
    from pnwstore import WaveformClient
    PNW = WaveformClient()
except ImportError:
    PNW = None


def sample(df, cls, n, rng):
    if "trace_missing_channel" in df:
        df = df[df.trace_missing_channel == 0]
    df = df[df.station_channel_code.isin(["HH", "BH", "EH", "EN", "HN"]) & df.station_network_code.isin(["UW", "CC"])]
    snr = df.trace_snr_db.astype(str).str.split("|").str[-1].astype(float)
    df = df[snr > 5]
    df = df[pd.to_datetime(df.trace_start_time, utc=True, format="mixed").dt.year <= 2022]   # pnwstore coverage
    df = df.drop_duplicates("event_id")                     # one trace per event
    df = df.sample(min(n, len(df)), random_state=rng).copy()
    fs = df.trace_sampling_rate_hz
    p = df.trace_P_arrival_sample.fillna(7000) / fs
    df["onset"] = [UTCDateTime(t) + float(s) for t, s in zip(df.trace_start_time, p)]
    df["cls"] = cls
    return df


def fetch(row):
    t0, t1 = row.onset - PRE, row.onset + POST
    net, sta, cha = row.station_network_code, row.station_code, row.station_channel_code + "?"
    st = obspy.Stream()
    if PNW is not None:
        try:
            st = PNW.get_waveforms(network=net, station=sta, channel=cha, location="*", starttime=t0, endtime=t1)
        except Exception:
            st = obspy.Stream()

    return clean_stream(st) if len(st) else None


def main():
    c = pd.read_csv(META + "comcat/metadata.csv", low_memory=False)
    e = pd.read_csv(META + "exotic/metadata.csv", low_memory=False)
    rng = 0
    ev = pd.concat([sample(c[c.source_type == "explosion"], "px", args.n, rng),
                    sample(c[c.source_type == "earthquake"], "eq", args.n, rng),
                    sample(e[e.source_type == "surface event"], "su", args.n, rng)], ignore_index=True)
    print(ev.cls.value_counts().to_dict())

    # sequential: one pnwstore client is not safe to share across threads
    streams = [fetch(r) for _, r in ev.iterrows()]
    print("fetched", sum(s is not None for s in streams), "of", len(ev))

    det = GPUDetector()
    m = det.model
    P = np.full((len(ev), len(OFFSETS), 4), np.nan, dtype=np.float32)
    for i, st in enumerate(streams):
        if st is None:
            continue
        det.resample_stream(st)
        comp_dict, _ = m._build_comp_dict(st, True)
        groups = m._grouping.group_stream(st, strict=False, min_length_s=(IN_SAMPLES - 1) / FS, comp_dict=comp_dict)
        if not groups:
            continue
        t0, block, _ = m.stream_to_array(groups[0], {"stride": 50, "sampling_rate": FS})
        ip = int(round((ev.onset[i] - t0) * FS))
        starts = ip - OFFSETS * FS
        ok = (starts >= 0) & (starts + IN_SAMPLES <= block.shape[-1])
        if ok.sum() < len(OFFSETS) * 0.9:
            continue
        x = torch.tensor(np.stack([block[:, s:s + IN_SAMPLES] for s in starts[ok]]), dtype=torch.float32, device=det.dev)
        with torch.no_grad():
            P[i, ok] = torch.softmax(m(det.preprocess(x)), -1).cpu().numpy()
    keep = ~np.isnan(P).all((1, 2))
    print("usable", keep.sum(), "of", len(ev))
    np.savez(args.out, P=P[keep], offsets=OFFSETS, cls=ev.cls.values[keep],
             event_id=ev.event_id.values[keep], sta=(ev.station_network_code + "." + ev.station_code).values[keep])


if __name__ == "__main__":
    main()
