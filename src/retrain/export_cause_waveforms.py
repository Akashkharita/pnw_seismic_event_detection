"""Waveforms for the "root cause" chapter (Oct 29-30) of the progress report (dashboard/association): how px_diag.py
measured duration, spectrum and timing, shown on real traces, and representative traces of the four families.

  families   training su, training px (velocity events.h5, catalog pick as onset), summit su, summit px (the gate_v6
             detections the model called su / px, onset from su_features.detect_onset). Same populations and the
             same feature values as /data/wsd01/ak287/px_diag/{train,summit}_feats.csv.
  examples   per family, the N_EX traces closest to the family's median duration and median peak frequency (log
             scale, z-scored), among traces with SNR >= SNR_MIN so the shape is visible. Each is re-measured here
             with su_features (envelope, threshold, duration span, Welch spectrum, peak frequency) and checked
             against the stored value.
  worked     the summit su example with the best SNR, drawn step by step.
  hours      local hour (UTC-8) histogram per family, for the timing panel.

Run with the surface env from the repo root:
    ~/miniconda3/envs/surface/bin/python src/retrain/export_cause_waveforms.py
        -> dashboard/association/data/cause_waveforms.json
"""
import os, sys, glob, json
import numpy as np, pandas as pd, h5py, obspy
from obspy import UTCDateTime
from scipy.signal import welch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import su_features as S

PXD, DATA, GATE = "/data/wsd01/ak287/px_diag", "/data/wsd01/ak287/quakexnet_retrain_vel", "/data/wsd01/ak287/gate_v6"
OUT = "dashboard/association/data/cause_waveforms.json"
FS, ONSET, PRE, POST = 50, 5500, 20, 80
N_EX, SNR_MIN, NPT = 3, 15.0, 1000

tr_ = pd.read_csv(f"{PXD}/train_feats.csv")
# exotic su carry no origin time: take their hour from the pick (same UTC-8 convention as px_diag)
tr_["local_hour"] = tr_.local_hour.fillna((tr_.onset.str[11:13].astype(float) - 8) % 24)
sm_ = pd.read_csv(f"{PXD}/summit_feats.csv")
FAM = {"train_su": tr_[tr_.cls == "su"], "train_px": tr_[tr_.cls == "px"],
       "summit_su": sm_[sm_.cls == "su"], "summit_px": sm_[sm_.cls == "px"]}
NET = {os.path.basename(f).split("_")[0].split(".")[1]: os.path.basename(f).split(".")[0]
       for f in glob.glob(f"{GATE}/*/*_events.csv")}


def pick(d):
    d = d.dropna(subset=["duration_s", "peak_freq_hz", "snr_db"])
    a, b = np.log(d.duration_s), np.log(d.peak_freq_hz)
    dist = ((a - a.median()) / a.std()) ** 2 + ((b - b.median()) / b.std()) ** 2
    c = d.assign(dist=dist)[d.snr_db >= SNR_MIN].sort_values("dist")
    key = "event_id" if "event_id" in c else "onset"
    return c.drop_duplicates(key).drop_duplicates("station_code" if "station_code" in c else "station").head(N_EX)


def train_trace(row):
    with h5py.File(f"{DATA}/events.h5") as f:
        z = f["X"][int(row), 2, ONSET - PRE * FS:ONSET + POST * FS]
    return obspy.Trace(np.asarray(z, np.float64), header=dict(sampling_rate=FS))


def summit_trace(sta, onset):
    from daily_detection_gpu import clean_stream
    from pnwstore import WaveformClient
    from response import to_velocity
    on = UTCDateTime(onset)
    st = WaveformClient().get_waveforms(network=NET[sta], station=sta, channel="*Z", location="*",
                                        starttime=on - 300, endtime=on + 300)
    st = clean_stream(st); to_velocity(st)
    tr = [t for t in st if t.stats.channel.endswith("Z")][0]
    tr.resample(FS)
    return tr.slice(on - PRE, on + POST)


def minmax(x, n=NPT):
    """min/max pairs per bin, so spikes survive the decimation."""
    k = len(x) // (n // 2)
    y = x[:k * (n // 2)].reshape(-1, k)
    return np.column_stack([y.min(1), y.max(1)]).ravel()


def measure(tr, rec):
    """Re-run su_features on one trace and keep every intermediate the page draws."""
    f = S.extract_features(tr, pre_seconds=PRE)
    w = tr.copy(); w.detrend("demean"); w.detrend("linear"); w.taper(0.05)
    w.filter("bandpass", freqmin=S.FREQ_MIN, freqmax=S.FREQ_MAX, corners=4, zerophase=True)
    x = w.data.astype(np.float64)
    env = S.compute_envelope(x, FS)
    noise = float(np.median(env[:int((PRE - 5) * FS)]))
    pk, ip = env.max(), int(np.argmax(env))
    th = max(S.NOISE_FACTOR * noise, 0.1 * pk)
    lo = np.where(env[:ip + 1] < th)[0]; lo = int(lo[-1]) if lo.size else 0
    hi = np.where(env[ip:] < th)[0]; hi = ip + int(hi[0]) if hi.size else len(env) - 1
    a, b = S.event_window(x, FS, noise)
    ev = x[a:b + 1]
    fr, p = welch(ev, fs=FS, nperseg=int(min(len(ev), max(256, FS * 4))))
    m = (fr >= S.FREQ_MIN) & (fr <= S.FREQ_MAX)
    # the RMS profile detect_onset walks back on (summit onsets came from it; training used the catalog pick)
    rms, ts = S.rms_profile(x, FS)
    nz = float(np.percentile(rms, S.NOISE_PCTL))
    sc = np.abs(x).max()
    hour = rec.local_hour
    out = dict(
        dur=round(f["duration_s"], 2), pf=round(f["peak_freq_hz"], 2), stored_dur=round(rec.duration_s, 2),
        stored_pf=round(rec.peak_freq_hz, 2), snr=round(float(rec.snr_db), 1), hour=int(hour) if hour == hour else None,
        sta=rec.station_code if "station_code" in rec else rec.station, onset=str(rec.onset)[:19],
        t_peak=round(ip / FS - PRE, 2), t_lo=round(lo / FS - PRE, 2), t_hi=round(hi / FS - PRE, 2),
        t_wa=round(a / FS - PRE, 2), t_wb=round(b / FS - PRE, 2),
        w=np.round(minmax(x / sc), 3).tolist(), env=np.round(env[::5] / sc, 4).tolist(),
        thr=round(th / sc, 4), noise=round(noise / sc, 4), peak=round(pk / sc, 4),
        f=np.round(fr[m], 2).tolist(), p=np.round(p[m] / p[m].max(), 4).tolist(),
        rms_t=np.round(ts + S.RMS_WIN_SEC / 2 - PRE, 1).tolist(), rms=np.round(rms / sc, 4).tolist(),
        rms_noise=round(nz / sc, 4), peak_vel=float(sc),
    )
    if "event_id" in rec:
        out.update(event=rec.event_id, d_note=f"{rec.station_network_code}.{rec.station_code}",
                   origin=str(rec.source_origin_time)[:19])
    return out


res = {}
for k, d in FAM.items():
    ex = []
    for _, r in pick(d).iterrows():
        try:
            t = train_trace(r.row) if k.startswith("train") else summit_trace(r.station, r.onset)
            e = measure(t, r)
        except Exception as err:
            print(k, repr(err), flush=True); continue
        print(k, e["sta"], e["onset"], "dur", e["dur"], "vs", e["stored_dur"], "pf", e["pf"], "vs", e["stored_pf"], flush=True)
        ex.append(e)
    h = d.local_hour.dropna().astype(int) % 24
    res[k] = dict(n=int(len(d)), med_dur=round(float(d.duration_s.median()), 1), med_pf=round(float(d.peak_freq_hz.median()), 2),
                  short8=round(float((d.duration_s < 8).mean()), 2),
                  night=round(float(((h < 6) | (h >= 20)).mean()), 2),
                  hours=np.round(np.bincount(h, minlength=24) / len(h), 4).tolist(), ex=ex)
json.dump(dict(pre=PRE, post=POST, fs=FS, snr_min=SNR_MIN, fam=res), open(OUT, "w"), separators=(",", ":"))
print("wrote", OUT, os.path.getsize(OUT), "bytes")
